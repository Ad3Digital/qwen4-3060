#include "engine.hpp"
#include "json.hpp"

#include <arpa/inet.h>
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int) { g_stop = 1; }

static std::string trim_ws(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

static std::string render_json_content(const Json * v) {
    if (!v || v->is_null()) return "";
    if (v->is_string()) return v->s;
    if (v->is_array()) {
        std::string out;
        for (const auto & item : v->arr) {
            if (item.is_string()) out += item.s;
            else if (item.is_object()) {
                const Json * t = item.find("type");
                if (t && t->is_string() && t->s == "text") {
                    const Json * tx = item.find("text");
                    if (tx && tx->is_string()) out += tx->s;
                }
            }
        }
        return out;
    }
    return v->dump();
}

static void append_tokens(const Qwen4Tokenizer & tok, std::vector<int32_t> & ids,
                          const std::string & text, bool allow_special) {
    if (text.empty()) return;
    auto part = tok.encode(text, allow_special);
    ids.insert(ids.end(), part.begin(), part.end());
}

// Schema type map: tool_name -> (param_name -> json_schema_type)
using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

static ToolSchemaMap extract_tool_schemas(const Json * tools) {
    ToolSchemaMap out;
    if (!tools || !tools->is_array()) return out;
    for (const auto & t : tools->arr) {
        if (!t.is_object()) continue;
        const Json * fn = t.find("function");
        const Json & fobj = (fn && fn->is_object()) ? *fn : t;
        const Json * nm = fobj.find("name");
        if (!nm || !nm->is_string()) continue;
        auto & pmap = out[nm->s];
        const Json * params = fobj.find("parameters");
        if (params && params->is_object()) {
            const Json * props = params->find("properties");
            if (props && props->is_object()) {
                for (const auto & kv : props->obj) {
                    if (kv.second.is_object()) {
                        const Json * pt = kv.second.find("type");
                        if (pt && pt->is_string()) pmap[kv.first] = pt->s;
                    }
                }
            }
        }
    }
    return out;
}

// Exact Qwen4 official GGUF chat_template encoder (anti-injection: data uses allow_special=false!)
static std::vector<int32_t> build_qwen4_chat_tokens(const Qwen4Tokenizer & tok,
                                                    const Json & req,
                                                    const std::string & effort,
                                                    int & ckpt_len_out) {
    std::vector<int32_t> ids;
    auto emit_ctrl = [&](const std::string & s) { append_tokens(tok, ids, s, true); };
    auto emit_data = [&](const std::string & s) { append_tokens(tok, ids, s, false); };

    // 1. Qwen4 system preamble + optional <tools> block
    emit_ctrl("<|im_start|>");
    emit_data("system\nReasoning effort is set to " + effort + ".");
    const Json * tools = req.find("tools");
    if (tools && tools->is_array() && !tools->arr.empty()) {
        std::string tb = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                         "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto & t : tools->arr) {
            if (!t.is_object()) continue;
            if (t.find("type") && t.find("function")) {
                tb += t.dump() + "\n";
            } else if (const Json * fn = t.find("function")) {
                Json wrap = Json::make_object();
                wrap.set("type", Json::make_string("function"));
                wrap.set("function", *fn);
                tb += wrap.dump() + "\n";
            } else {
                Json wrap = Json::make_object();
                wrap.set("type", Json::make_string("function"));
                wrap.set("function", t);
                tb += wrap.dump() + "\n";
            }
        }
        tb += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
              "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
              "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
        emit_data(tb);
    }
    emit_ctrl("<|im_end|>");
    emit_data("\n");

    // 2. Conversation messages
    const Json * msgs = req.find("messages");
    if (msgs && msgs->is_array()) {
        for (const auto & m : msgs->arr) {
            if (!m.is_object()) continue;
            const Json * rj = m.find("role");
            std::string role = (rj && rj->is_string()) ? rj->s : "user";
            if (role == "developer") role = "system";

            if (role == "system" || role == "user") {
                emit_ctrl("<|im_start|>");
                emit_data(role + "\n" + render_json_content(m.find("content")));
                emit_ctrl("<|im_end|>");
                emit_data("\n");
            } else if (role == "assistant") {
                std::string reasoning;
                if (const Json * rc = m.find("reasoning_content")) reasoning = trim_ws(render_json_content(rc));
                else if (const Json * r2 = m.find("reasoning")) reasoning = trim_ws(render_json_content(r2));
                std::string content = trim_ws(render_json_content(m.find("content")));

                emit_ctrl("<|im_start|>");
                emit_data("assistant\n");
                emit_ctrl("<think>");
                emit_data(reasoning);
                emit_ctrl("</think>");
                emit_data(content);

                const Json * tcs = m.find("tool_calls");
                if (tcs && tcs->is_array()) {
                    for (const auto & tc : tcs->arr) {
                        if (!tc.is_object()) continue;
                        const Json * fn = tc.find("function");
                        const Json & fobj = (fn && fn->is_object()) ? *fn : tc;
                        const Json * nm = fobj.find("name");
                        std::string fname = (nm && nm->is_string()) ? nm->s : "";
                        Json args_obj = Json::make_object();
                        if (const Json * aj = fobj.find("arguments")) {
                            if (aj->is_object()) args_obj = *aj;
                            else if (aj->is_string() && !trim_ws(aj->s).empty()) {
                                Json parsed;
                                if (Json::try_parse(aj->s, parsed) && parsed.is_object()) args_obj = std::move(parsed);
                            }
                        }
                        emit_ctrl("<tool_call>");
                        emit_data("\n<function=" + fname + ">\n");
                        for (const auto & kv : args_obj.obj) {
                            emit_data("<parameter=" + kv.first + ">\n");
                            emit_data(kv.second.is_string() ? kv.second.s : kv.second.dump());
                            emit_data("\n</parameter>\n");
                        }
                        emit_data("</function>\n");
                        emit_ctrl("</tool_call>");
                    }
                }
                emit_ctrl("<|im_end|>");
                emit_data("\n");
            } else if (role == "tool") {
                emit_ctrl("<|im_start|>");
                emit_data("tool\n" + render_json_content(m.find("content")) + "\n");
                emit_ctrl("<|im_end|>");
                emit_data("\n");
            }
        }
    }

    // Exact multi-turn checkpoint boundary (before assistant generation prefix!)
    ckpt_len_out = (int)ids.size();

    // 3. Generation prompt
    emit_ctrl("<|im_start|>");
    emit_data("assistant\n");
    emit_ctrl("<think>");
    if (effort == "off") emit_ctrl("</think>");
    return ids;
}

struct ParsedCompletion {
    std::string reasoning;
    std::string content;
    Json tool_calls = Json::make_array();
};

static ParsedCompletion parse_qwen4_completion(const std::string & raw,
                                               const std::string & effort,
                                               bool stopped_eos,
                                               const ToolSchemaMap & schemas) {
    ParsedCompletion res;
    std::string visible;
    if (effort != "off") {
        size_t close_t = raw.find("</think>");
        if (close_t != std::string::npos) {
            res.reasoning = trim_ws(raw.substr(0, close_t));
            visible = raw.substr(close_t + 8);
        } else if (!stopped_eos) {
            res.reasoning = trim_ws(raw);
            return res;
        } else {
            visible = raw;
        }
    } else {
        visible = raw;
    }

    std::string clean;
    size_t pos = 0;
    int call_idx = 0;
    while (pos < visible.size()) {
        size_t s = visible.find("<tool_call>", pos);
        if (s == std::string::npos) {
            clean.append(visible, pos, std::string::npos);
            break;
        }
        clean.append(visible, pos, s - pos);
        size_t body_start = s + 11;
        size_t e = visible.find("</tool_call>", body_start);
        if (e == std::string::npos) {
            // Truncated unclosed <tool_call> (e.g. hit max_tokens): do NOT emit broken partial tool call!
            clean.append(visible, s, std::string::npos);
            break;
        }
        std::string block = visible.substr(body_start, e - body_start);
        pos = e + 12;

        size_t fpos = block.find("<function=");
        if (fpos != std::string::npos) {
            size_t fgt = block.find('>', fpos + 10);
            if (fgt != std::string::npos) {
                std::string fname = trim_ws(block.substr(fpos + 10, fgt - (fpos + 10)));
                Json args = Json::make_object();
                auto sit = schemas.find(fname);
                size_t pcur = fgt + 1;
                while (true) {
                    size_t pp = block.find("<parameter=", pcur);
                    if (pp == std::string::npos) break;
                    size_t pgt = block.find('>', pp + 11);
                    if (pgt == std::string::npos) break;
                    std::string pname = trim_ws(block.substr(pp + 11, pgt - (pp + 11)));
                    size_t pend = block.find("</parameter>", pgt + 1);
                    if (pend == std::string::npos) break;
                    std::string pval = block.substr(pgt + 1, pend - (pgt + 1));
                    if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
                    if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                    pcur = pend + 12;

                    std::string expected_type;
                    if (sit != schemas.end()) {
                        auto pit = sit->second.find(pname);
                        if (pit != sit->second.end()) expected_type = pit->second;
                    }
                    Json jval;
                    if (expected_type == "string") {
                        jval = Json::make_string(pval);
                    } else if (!expected_type.empty()) {
                        if (!Json::try_parse(trim_ws(pval), jval)) jval = Json::make_string(pval);
                    } else {
                        std::string tv = trim_ws(pval);
                        if (!tv.empty() && (tv[0] == '[' || tv[0] == '{' || tv == "true" || tv == "false" || tv == "null") &&
                            Json::try_parse(tv, jval)) {
                            // keep typed JSON
                        } else {
                            jval = Json::make_string(pval);
                        }
                    }
                    args.set(pname, std::move(jval));
                }

                Json fn_obj = Json::make_object();
                fn_obj.set("name", Json::make_string(fname));
                fn_obj.set("arguments", Json::make_string(args.dump()));

                Json call_obj = Json::make_object();
                call_obj.set("id", Json::make_string("call_" + std::to_string(call_idx++)));
                call_obj.set("type", Json::make_string("function"));
                call_obj.set("function", std::move(fn_obj));
                res.tool_calls.arr.push_back(std::move(call_obj));
            }
        }
    }
    res.content = trim_ws(clean);
    return res;
}

static bool send_raw(int fd, const std::string & data) {
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static void send_http(int fd, int status, const std::string & status_text, const std::string & content_type, const std::string & body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_raw(fd, oss.str());
}

static void run_server(Qwen4Engine & engine, int port, const std::string & default_effort, const std::string & model_alias) {
    struct sigaction sa{};
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
    ::signal(SIGPIPE, SIG_IGN);

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = ::inet_addr("127.0.0.1");
    addr.sin_port = htons((uint16_t)port);
    if (::bind(srv, (sockaddr *)&addr, sizeof(addr)) < 0 || ::listen(srv, 16) < 0) {
        std::perror("bind/listen");
        return;
    }
    fprintf(stderr, "[qwen4-3060] OpenAI server listening on http://127.0.0.1:%d (model=%s, reasoning=%s)\n",
            port, model_alias.c_str(), default_effort.c_str());

    while (!g_stop) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;

        std::string req;
        char buf[8192];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            ssize_t n = ::recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            if (header_end == std::string::npos) {
                header_end = req.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    std::string hdr_lower = req.substr(0, header_end);
                    std::transform(hdr_lower.begin(), hdr_lower.end(), hdr_lower.begin(),
                                   [](unsigned char c) { return (char)std::tolower(c); });
                    size_t cl = hdr_lower.find("content-length:");
                    if (cl != std::string::npos) content_len = (size_t)std::atoll(hdr_lower.c_str() + cl + 15);
                }
            }
            if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
        }

        if (req.rfind("GET /health", 0) == 0) {
            send_http(cli, 200, "OK", "application/json", "{\"status\":\"ok\"}");
            ::close(cli);
            continue;
        }
        if (req.rfind("GET /v1/models", 0) == 0) {
            Json m = Json::make_object();
            m.set("id", Json::make_string(model_alias));
            m.set("object", Json::make_string("model"));
            Json data = Json::make_array();
            data.arr.push_back(std::move(m));
            Json out = Json::make_object();
            out.set("object", Json::make_string("list"));
            out.set("data", std::move(data));
            send_http(cli, 200, "OK", "application/json", out.dump());
            ::close(cli);
            continue;
        }
        if (req.rfind("POST /v1/chat/completions", 0) == 0 || req.rfind("POST /v1/completions", 0) == 0) {
            bool is_chat = req.rfind("POST /v1/chat/completions", 0) == 0;
            std::string body = (header_end != std::string::npos) ? req.substr(header_end + 4, content_len) : "";
            Json jreq;
            if (!Json::try_parse(body, jreq) || !jreq.is_object()) {
                send_http(cli, 400, "Bad Request", "application/json", "{\"error\":\"invalid JSON body\"}");
                ::close(cli);
                continue;
            }

            std::string effort = default_effort;
            if (const Json * re = jreq.find("reasoning_effort"); re && re->is_string()) {
                effort = re->s;
            } else if (const Json * et = jreq.find("enable_thinking"); et && et->is_bool()) {
                effort = et->b ? "high" : "off";
            }

            int default_max = (effort == "off") ? 512 : 4096;
            int max_tokens = default_max;
            if (const Json * mt = jreq.find("max_tokens"); mt && mt->is_number()) max_tokens = (int)mt->n;
            else if (const Json * mct = jreq.find("max_completion_tokens"); mct && mct->is_number()) max_tokens = (int)mct->n;
            float temp = 0.0f;
            if (const Json * tj = jreq.find("temperature"); tj && tj->is_number()) temp = (float)tj->n;
            float top_p = 0.95f;
            if (const Json * pj = jreq.find("top_p"); pj && pj->is_number()) top_p = (float)pj->n;
            int top_k = 20;
            if (const Json * kj = jreq.find("top_k"); kj && kj->is_number()) top_k = (int)kj->n;
            bool stream = false;
            if (const Json * sj = jreq.find("stream"); sj && sj->is_bool()) stream = sj->b;
            bool cache_prompt = true;
            if (const Json * cj = jreq.find("cache_prompt"); cj && cj->is_bool()) cache_prompt = cj->b;

            std::vector<std::string> stops;
            if (const Json * stj = jreq.find("stop")) {
                if (stj->is_string() && !stj->s.empty()) stops.push_back(stj->s);
                else if (stj->is_array()) {
                    for (const auto & item : stj->arr)
                        if (item.is_string() && !item.s.empty()) stops.push_back(item.s);
                }
            }

            std::vector<int32_t> ids;
            int ckpt_len = -1;
            ToolSchemaMap schemas;
            if (is_chat) {
                schemas = extract_tool_schemas(jreq.find("tools"));
                ids = build_qwen4_chat_tokens(engine.gguf.tok, jreq, effort, ckpt_len);
                if (!cache_prompt) ckpt_len = -1;
            } else {
                std::string prompt = render_json_content(jreq.find("prompt"));
                ids = engine.gguf.tok.encode(prompt, true);
                if (cache_prompt) ckpt_len = (int)ids.size();
            }
            if (!cache_prompt) engine.reset_state();

            if (stream) {
                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n\r\n";
                if (is_chat) {
                    hdr += "data: {\"id\":\"q4-1\",\"object\":\"chat.completion.chunk\",\"model\":" + Json::escape_str(model_alias) + ","
                           "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
                }
                if (!send_raw(cli, hdr)) { ::close(cli); continue; }
            }

            struct StreamCtx {
                int fd;
                bool is_chat;
                bool stream;
                bool client_ok = true;
                std::string model_alias;
                std::vector<std::string> stops;
                std::string gen_text;
                std::string pending;

                bool emit_delta(const std::string & s) {
                    if (s.empty()) return client_ok;
                    gen_text += s;
                    if (!stream) return true;
                    std::string ev = is_chat
                        ? ("data: {\"id\":\"q4-1\",\"object\":\"chat.completion.chunk\",\"model\":" + Json::escape_str(model_alias) + ","
                           "\"choices\":[{\"index\":0,\"delta\":{\"content\":" + Json::escape_str(s) + "},\"finish_reason\":null}]}\n\n")
                        : ("data: {\"id\":\"q4-1\",\"object\":\"text_completion\",\"model\":" + Json::escape_str(model_alias) + ","
                           "\"choices\":[{\"index\":0,\"text\":" + Json::escape_str(s) + ",\"finish_reason\":null}]}\n\n");
                    client_ok = send_raw(fd, ev);
                    return client_ok;
                }
            } sctx{cli, is_chat, stream, true, model_alias, std::move(stops), "", ""};

            auto on_tok = [](int32_t, const std::string & piece, void * ud) -> bool {
                auto * c = (StreamCtx *)ud;
                if (c->stops.empty()) return c->emit_delta(piece);
                c->pending += piece;
                size_t best_hit = std::string::npos;
                for (const auto & st : c->stops) {
                    size_t h = c->pending.find(st);
                    if (h != std::string::npos && (best_hit == std::string::npos || h < best_hit)) best_hit = h;
                }
                if (best_hit != std::string::npos) {
                    c->emit_delta(c->pending.substr(0, best_hit));
                    c->pending.clear();
                    return false;
                }
                size_t keep_tail = 0;
                for (const auto & st : c->stops) {
                    size_t max_k = std::min(c->pending.size(), st.size() - 1);
                    for (size_t k = max_k; k > keep_tail; --k) {
                        if (c->pending.compare(c->pending.size() - k, k, st, 0, k) == 0) { keep_tail = k; break; }
                    }
                }
                if (c->pending.size() > keep_tail) {
                    size_t flush_n = c->pending.size() - keep_tail;
                    if (!c->emit_delta(c->pending.substr(0, flush_n))) return false;
                    c->pending.erase(0, flush_n);
                }
                return true;
            };

            StepStats st{};
            try {
                engine.generate(ids, max_tokens, temp, top_p, top_k, &st, on_tok, &sctx, cache_prompt, ckpt_len);
            } catch (const std::exception & ex) {
                fprintf(stderr, "[err] %s\n", ex.what());
                if (!stream) {
                    Json err = Json::make_object();
                    err.set("error", Json::make_string(ex.what()));
                    send_http(cli, 400, "Bad Request", "application/json", err.dump());
                }
                ::close(cli);
                continue;
            }
            if (!sctx.pending.empty() && sctx.client_ok) sctx.emit_delta(sctx.pending);

            const int new_prompt_toks = std::max(0, st.prompt_tokens - st.cached_tokens);
            double gen_tps = st.decode_ms > 0 ? (st.gen_tokens * 1000.0 / st.decode_ms) : 0.0;
            double pp_tps  = st.prefill_ms > 0 ? ((new_prompt_toks > 0 ? new_prompt_toks : st.prompt_tokens) * 1000.0 / st.prefill_ms) : 0.0;

            Json usage = Json::make_object();
            usage.set("prompt_tokens", Json::make_number(st.prompt_tokens));
            usage.set("cached_tokens", Json::make_number(st.cached_tokens));
            usage.set("completion_tokens", Json::make_number(st.gen_tokens));
            usage.set("total_tokens", Json::make_number(st.prompt_tokens + st.gen_tokens));

            Json timings = Json::make_object();
            timings.set("prompt_n", Json::make_number(st.prompt_tokens));
            timings.set("cache_n", Json::make_number(st.cached_tokens));
            timings.set("prompt_ms", Json::make_number(st.prefill_ms));
            timings.set("prompt_per_second", Json::make_number(pp_tps));
            timings.set("predicted_n", Json::make_number(st.gen_tokens));
            timings.set("predicted_ms", Json::make_number(st.decode_ms));
            timings.set("predicted_per_second", Json::make_number(gen_tps));

            if (stream) {
                fprintf(stderr, "[req] prompt=%d (cached=%d, %.1f tok/s) gen=%d (%.1f tok/s) [sse]\n",
                        st.prompt_tokens, st.cached_tokens, pp_tps, st.gen_tokens, gen_tps);
                if (sctx.client_ok) {
                    Json fin = Json::make_object();
                    fin.set("id", Json::make_string("q4-1"));
                    fin.set("object", Json::make_string(is_chat ? "chat.completion.chunk" : "text_completion"));
                    fin.set("model", Json::make_string(model_alias));
                    Json ch = Json::make_object();
                    ch.set("index", Json::make_number(0));
                    if (is_chat) ch.set("delta", Json::make_object());
                    else ch.set("text", Json::make_string(""));
                    ch.set("finish_reason", Json::make_string(st.stopped_eos ? "stop" : "length"));
                    Json chs = Json::make_array();
                    chs.arr.push_back(std::move(ch));
                    fin.set("choices", std::move(chs));
                    fin.set("usage", std::move(usage));
                    fin.set("timings", std::move(timings));
                    send_raw(cli, "data: " + fin.dump() + "\n\ndata: [DONE]\n\n");
                }
                ::close(cli);
                continue;
            }

            Json resp = Json::make_object();
            resp.set("id", Json::make_string("q4-1"));
            resp.set("object", Json::make_string(is_chat ? "chat.completion" : "text_completion"));
            resp.set("model", Json::make_string(model_alias));
            Json ch = Json::make_object();
            ch.set("index", Json::make_number(0));
            if (is_chat) {
                ParsedCompletion parsed = parse_qwen4_completion(sctx.gen_text, effort, st.stopped_eos, schemas);
                Json msg = Json::make_object();
                msg.set("role", Json::make_string("assistant"));
                msg.set("content", Json::make_string(parsed.content));
                if (!parsed.reasoning.empty()) msg.set("reasoning_content", Json::make_string(parsed.reasoning));
                bool has_tools = !parsed.tool_calls.arr.empty();
                if (has_tools) msg.set("tool_calls", std::move(parsed.tool_calls));
                ch.set("message", std::move(msg));
                ch.set("finish_reason", Json::make_string(has_tools ? "tool_calls" : (st.stopped_eos ? "stop" : "length")));
                fprintf(stderr, "[req] prompt=%d (cached=%d, %.1f tok/s) gen=%d (%.1f tok/s)%s\n",
                        st.prompt_tokens, st.cached_tokens, pp_tps, st.gen_tokens, gen_tps,
                        has_tools ? " [tools]" : "");
            } else {
                ch.set("text", Json::make_string(sctx.gen_text));
                ch.set("finish_reason", Json::make_string(st.stopped_eos ? "stop" : "length"));
                fprintf(stderr, "[req] prompt=%d (cached=%d, %.1f tok/s) gen=%d (%.1f tok/s)\n",
                        st.prompt_tokens, st.cached_tokens, pp_tps, st.gen_tokens, gen_tps);
            }
            Json chs = Json::make_array();
            chs.arr.push_back(std::move(ch));
            resp.set("choices", std::move(chs));
            resp.set("usage", std::move(usage));
            resp.set("timings", std::move(timings));
            send_http(cli, 200, "OK", "application/json", resp.dump());
            ::close(cli);
            continue;
        }
        send_http(cli, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
        ::close(cli);
    }
    ::close(srv);
}

static std::vector<int32_t> parse_token_list(const std::string & s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

static void print_usage() {
    printf("Usage: qwen4-3060 -m MODEL.gguf [-p PROMPT | --tokens 1,2,3 | --serve PORT | --bench N | --profile]\n"
           "  -m, --model PATH       Path to Qwen4-35B-A3B GGUF (or set QWEN4_MODEL env var)\n"
           "  --alias NAME           Model name reported by OpenAI API (default qwen4-35b-a3b)\n"
           "  --ctx N                Max context length (default 8192)\n"
           "  --vram-reserve MB      VRAM headroom kept free for desktop (default 768)\n"
           "  --reasoning LEVEL      Default reasoning effort: off|low|high|xhigh (default off)\n"
           "  --thinking             Shortcut for --reasoning high\n"
           "  --no-graph             Disable CUDA Graph capture\n"
           "  --chat                 Wrap CLI prompt in Qwen4 chat template\n"
           "  --dump-top10           Print top-10 logits after prompt for verification\n");
}

int main(int argc, char ** argv) {
    std::string model_path;
    if (const char * env_m = std::getenv("QWEN4_MODEL")) model_path = env_m;
    std::string model_alias = "qwen4-35b-a3b";
    std::string prompt;
    std::string token_ids_str;
    EngineOptions opts;
    int max_tokens = 128;
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 20;
    int serve_port = 0;
    bool chat_wrap = false;
    std::string reasoning_effort = "off";
    bool dump_top10 = false;
    bool do_profile = false;
    int bench_gen = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--alias" && i + 1 < argc) model_alias = argv[++i];
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) token_ids_str = argv[++i];
        else if ((a == "-n" || a == "--max-tokens") && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) opts.max_ctx = std::atoi(argv[++i]);
        else if (a == "--vram-reserve" && i + 1 < argc) opts.vram_reserve_mb = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)std::atof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = (float)std::atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
        else if (a == "--no-graph") opts.use_cuda_graph = false;
        else if (a == "--chat") chat_wrap = true;
        else if (a == "--thinking") reasoning_effort = "high";
        else if (a == "--reasoning" && i + 1 < argc) {
            reasoning_effort = argv[++i];
            if (reasoning_effort == "on") reasoning_effort = "high";
        }
        else if (a == "--dump-top10") dump_top10 = true;
        else if (a == "--profile") do_profile = true;
        else if (a == "--bench" && i + 1 < argc) bench_gen = std::atoi(argv[++i]);
        else if (a == "--serve" && i + 1 < argc) serve_port = std::atoi(argv[++i]);
        else if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        }
    }

    if (model_path.empty()) {
        fprintf(stderr, "Error: specify a GGUF model with -m /path/to/model.gguf or QWEN4_MODEL.\n\n");
        print_usage();
        return 1;
    }

    Qwen4Engine engine;
    engine.load(model_path, opts);

    if (serve_port > 0) {
        run_server(engine, serve_port, reasoning_effort, model_alias);
        return 0;
    }

    if (do_profile) {
        engine.reset_state();
        for (int i = 0; i < 5; ++i) engine.forward_token(100 + i, true);
        engine.profile_step(200);
        engine.profile_step(201);
        return 0;
    }

    if (bench_gen > 0) {
        std::vector<int32_t> warm_ids = engine.gguf.tok.encode("Explain how a GPU works in one paragraph.");
        engine.reset_state();
        StepStats st{};
        engine.generate(warm_ids, bench_gen, 0.0f, 1.0f, 1, &st);
        printf("BENCH: prompt=%d tok (%.2f ms, %.1f tok/s) | decode=%d tok (%.2f ms, %.2f tok/s)\n",
               st.prompt_tokens, st.prefill_ms, st.prompt_tokens * 1000.0 / st.prefill_ms,
               st.gen_tokens, st.decode_ms, st.gen_tokens * 1000.0 / st.decode_ms);
        return 0;
    }

    std::vector<int32_t> ids;
    if (!token_ids_str.empty()) {
        ids = parse_token_list(token_ids_str);
    } else {
        if (prompt.empty()) prompt = "Qual e a capital do Brasil?";
        if (chat_wrap) {
            Json req = Json::make_object();
            Json msg = Json::make_object();
            msg.set("role", Json::make_string("user"));
            msg.set("content", Json::make_string(prompt));
            Json msgs = Json::make_array();
            msgs.arr.push_back(std::move(msg));
            req.set("messages", std::move(msgs));
            int dummy_ckpt = 0;
            ids = build_qwen4_chat_tokens(engine.gguf.tok, req, reasoning_effort, dummy_ckpt);
        } else {
            ids = engine.gguf.tok.encode(prompt);
        }
    }

    if (dump_top10) {
        engine.reset_state();
        for (size_t i = 0; i < ids.size(); ++i) {
            engine.forward_token(ids[i], i + 1 == ids.size());
        }
        std::vector<float> logits;
        engine.get_logits(logits);
        std::vector<int32_t> ord(logits.size());
        for (size_t i = 0; i < ord.size(); ++i) ord[i] = (int32_t)i;
        std::partial_sort(ord.begin(), ord.begin() + 10, ord.end(),
                          [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        printf("TOP-10 LOGITS after %zu tokens:\n", ids.size());
        for (int i = 0; i < 10; ++i) {
            int32_t id = ord[i];
            printf("  #%d id=%6d logit=%8.4f piece=%s\n", i + 1, id, logits[id],
                   Json::escape_str(engine.gguf.tok.decode_token(id)).c_str());
        }
        return 0;
    }

    engine.reset_state();
    StepStats st{};
    auto on_tok = [](int32_t, const std::string & piece, void *) -> bool {
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        return true;
    };
    engine.generate(ids, max_tokens, temp, top_p, top_k, &st, on_tok, nullptr);
    printf("\n\n[stats] prompt: %d tok (%.1f tok/s) | gen: %d tok (%.2f tok/s)\n",
           st.prompt_tokens,
           st.prefill_ms > 0 ? st.prompt_tokens * 1000.0 / st.prefill_ms : 0.0,
           st.gen_tokens,
           st.decode_ms > 0 ? st.gen_tokens * 1000.0 / st.decode_ms : 0.0);
    return 0;
}
