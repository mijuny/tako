/**
 * tako Provider Extension for Pi (1.10+)
 *
 * Connects Pi directly to one or more bare-metal `tako serve` instances while
 * reusing Pi's native `openai-completions` streaming, tools, compaction, and
 * `codemode` pipeline.
 *
 * Configuration (checked in order):
 *   1. Environment variables:
 *        TAKO_ENDPOINTS  Comma-separated list: "local=http://127.0.0.1:8098,gpu=http://127.0.0.1:8099"
 *                        (optional per-endpoint key via TAKO_API_KEY_<NAME_UPPER>)
 *        TAKO_BASE_URL   Single server URL (default: http://127.0.0.1:8098)
 *        TAKO_API_KEY    Bearer token / API key (default: "tako")
 *   2. Optional user config file: `~/.pi/agent/tako.json`
 *        {
 *          "endpoints": [
 *            { "tag": "gpu", "name": "Mistral 5 Nano (GPU)", "url": "http://127.0.0.1:8099", "apiKey": "tako", "contextWindow": 65536 },
 *            { "tag": "local", "name": "Qwen4 (local)", "url": "http://127.0.0.1:8098", "apiKey": "tako", "contextWindow": 32768 }
 *          ]
 *        }
 *
 * Features:
 *   - Auto-discovers real `max_ctx`, model family (qwen4 | mistral5), device, backend, MTP, and hybrid_moe mode from `/health`
 *   - Injects `X-Tako-Session` on every request so `tako serve` pins the active session's prefix-cache slot
 *   - Moves Pi's trailing `<cwd>` system-prompt block into the first user message so system + tools
 *     stay byte-identical across directories and share one cached prefix (opt out: TAKO_KEEP_CWD_IN_SYSTEM=1)
 *   - Displays live decode tok/s and prompt cache hit % in Pi's footer status bar
 *   - Adds `/tako` command to inspect live server status and refresh discovered models
 */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

interface TakoHealth {
  status?: string;
  backend?: string;
  device?: string;
  isa?: string;
  model?: string;
  family?: string;
  kv_cache?: string;
  mtp?: boolean;
  hybrid_moe?: boolean;
  layer_slice?: boolean;
  max_ctx?: number;
  last_tok_s?: number;
  last_prompt_tokens?: number;
  last_cached_tokens?: number;
}

interface EndpointSpec {
  tag: string;
  baseRoot: string; // e.g. http://127.0.0.1:8098
  apiKey: string;
  displayName?: string;
  fallbackContextWindow?: number;
}

interface TakoConfigFile {
  endpoints?: Array<{
    tag?: string;
    name?: string;
    url?: string;
    apiKey?: string;
    contextWindow?: number;
  }>;
}

const DEFAULT_CONTEXT_WINDOW = 32768;
const DEFAULT_MAX_TOKENS = 16384;
const PROBE_TIMEOUT_MS = 1500;

const QWEN4_COMPAT = {
  supportsStore: false,
  supportsDeveloperRole: false,
  supportsReasoningEffort: true,
  supportsUsageInStreaming: true,
  supportsMidConvoSystemMessages: true,
  requiresThinkingAsText: false,
  maxTokensField: "max_tokens" as const,
  thinkingFormat: "openai" as const,
};

// Qwen4 template effort levels: none/off, low (= minimal; both get a 1024-token soft cap), high
// (medium = high effort + 2048-token soft cap via tako's ThinkingBudget), xhigh.
const QWEN4_THINKING_MAP = {
  off: "none",
  minimal: "minimal",
  low: "low",
  medium: "medium",
  high: "high",
  xhigh: "xhigh",
} as const;

const MISTRAL5_THINKING_MAP = {
  off: "none",
  minimal: "low",
  low: "low",
  medium: "medium",
  high: "high",
  xhigh: "max",
} as const;

type TakoFamily = "qwen4" | "mistral5";

/** Prefer the server-reported `family` (tako >= v0.5.0); fall back to the model id for older servers. */
function resolveFamily(h: TakoHealth | null, modelId: string): TakoFamily {
  const f = h?.family?.trim().toLowerCase();
  if (f === "qwen4" || f === "mistral5") return f;
  return isMistral5Model(modelId) ? "mistral5" : "qwen4";
}

function isMistral5Model(modelId: string): boolean {
  const s = modelId.toLowerCase();
  return s.includes("mistral5") || s.includes("nemochonk") || s.includes("95b");
}

function stripTrailingSlash(url: string): string {
  return url.replace(/\/+$/, "").replace(/\/v1$/, "");
}

const TRAILING_CWD_RE = /\s*(<cwd>\n[^\n]*\n<\/cwd>)\s*$/;

/**
 * Move a trailing `<cwd>...</cwd>` block from the system message to the start of the first
 * user message. Returns a new payload, or undefined (leave unchanged) when the shape is not
 * the expected one. `tako serve` joins text parts with "\n\n", the same as the string form below.
 */
function moveCwdToFirstUserMessage(payload: unknown): unknown {
  const p = payload as { messages?: Array<{ role?: string; content?: unknown }> } | null;
  const msgs = p?.messages;
  if (!Array.isArray(msgs) || msgs.length < 2) return undefined;
  const sys = msgs[0];
  if (!sys || (sys.role !== "system" && sys.role !== "developer") || typeof sys.content !== "string") return undefined;
  const m = TRAILING_CWD_RE.exec(sys.content);
  if (!m) return undefined;
  const userIdx = msgs.findIndex((msg, i) => i > 0 && msg?.role === "user");
  if (userIdx < 0) return undefined;
  const cwdBlock = m[1];
  const user = msgs[userIdx];
  let newUserContent: unknown;
  if (typeof user.content === "string") {
    newUserContent = user.content.length > 0 ? `${cwdBlock}\n\n${user.content}` : cwdBlock;
  } else if (Array.isArray(user.content)) {
    newUserContent = [{ type: "text", text: cwdBlock }, ...user.content];
  } else {
    return undefined;
  }
  const out = msgs.slice();
  out[0] = { ...sys, content: sys.content.slice(0, m.index) };
  out[userIdx] = { ...user, content: newUserContent };
  return { ...p, messages: out };
}

function resolveKeyRef(raw: string | undefined, fallback: string): string {
  if (!raw || !raw.trim()) return fallback;
  const s = raw.trim();
  if (s.startsWith("$") && s.length > 1) {
    const name = s.startsWith("${") && s.endsWith("}") ? s.slice(2, -1) : s.slice(1);
    return process.env[name] || fallback;
  }
  return s;
}

function loadConfigFileEndpoints(defaultKey: string): EndpointSpec[] {
  const cfgPath = process.env.TAKO_CONFIG_PATH || path.join(os.homedir(), ".pi", "agent", "tako.json");
  try {
    if (!fs.existsSync(cfgPath)) return [];
    const parsed = JSON.parse(fs.readFileSync(cfgPath, "utf8")) as TakoConfigFile;
    if (!parsed || !Array.isArray(parsed.endpoints)) return [];
    const out: EndpointSpec[] = [];
    for (const item of parsed.endpoints) {
      if (!item || typeof item.url !== "string" || !item.url.trim()) continue;
      const tag = (typeof item.tag === "string" && item.tag.trim()) || `ep${out.length + 1}`;
      out.push({
        tag,
        baseRoot: stripTrailingSlash(item.url.trim()),
        apiKey: resolveKeyRef(item.apiKey, defaultKey),
        displayName: typeof item.name === "string" && item.name.trim() ? item.name.trim() : undefined,
        fallbackContextWindow:
          typeof item.contextWindow === "number" && item.contextWindow >= 1024
            ? item.contextWindow
            : undefined,
      });
    }
    return out;
  } catch {
    return [];
  }
}

function parseEndpoints(): EndpointSpec[] {
  const defaultKey = process.env.TAKO_API_KEY || "tako";
  const rawList = process.env.TAKO_ENDPOINTS?.trim();
  if (rawList) {
    const out: EndpointSpec[] = [];
    for (const part of rawList.split(",")) {
      const trimmed = part.trim();
      if (!trimmed) continue;
      const eq = trimmed.indexOf("=");
      if (eq > 0 && !trimmed.slice(0, eq).includes("://")) {
        const tag = trimmed.slice(0, eq).trim();
        const url = stripTrailingSlash(trimmed.slice(eq + 1).trim());
        const envKeyName = `TAKO_API_KEY_${tag.toUpperCase().replace(/[^A-Z0-9]/g, "_")}`;
        const apiKey = process.env[envKeyName] || defaultKey;
        if (url) out.push({ tag, baseRoot: url, apiKey });
      } else {
        const url = stripTrailingSlash(trimmed);
        out.push({ tag: `ep${out.length + 1}`, baseRoot: url, apiKey: defaultKey });
      }
    }
    if (out.length > 0) return out;
  }

  if (process.env.TAKO_BASE_URL?.trim()) {
    return [{ tag: "local", baseRoot: stripTrailingSlash(process.env.TAKO_BASE_URL.trim()), apiKey: defaultKey }];
  }

  const fromFile = loadConfigFileEndpoints(defaultKey);
  if (fromFile.length > 0) return fromFile;

  return [{ tag: "local", baseRoot: "http://127.0.0.1:8098", apiKey: defaultKey }];
}

async function fetchTakoHealth(ep: EndpointSpec, signal?: AbortSignal): Promise<TakoHealth | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), PROBE_TIMEOUT_MS);
  const onAbort = () => controller.abort();
  signal?.addEventListener("abort", onAbort, { once: true });
  try {
    const headers: Record<string, string> = {};
    if (ep.apiKey) headers["Authorization"] = `Bearer ${ep.apiKey}`;
    const res = await fetch(`${ep.baseRoot}/health`, {
      method: "GET",
      headers,
      signal: controller.signal,
    });
    if (!res.ok) return null;
    const data = (await res.json()) as TakoHealth;
    return data && typeof data === "object" ? data : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
}

function buildModeLabel(h: TakoHealth | null, tag: string, multi: boolean): string {
  const parts: string[] = [];
  if (multi) parts.push(tag);
  if (h?.backend) parts.push(h.backend);
  if (h?.hybrid_moe) parts.push("hybrid");
  else if (h?.mtp) parts.push("MTP");
  if (h?.kv_cache) parts.push(h.kv_cache);
  return parts.length > 0 ? parts.join(" ") : "tako";
}

function buildModelEntry(ep: EndpointSpec, h: TakoHealth | null, multi: boolean) {
  const baseId = h?.model?.trim() || "qwen4-35b-a3b";
  const isM5 = resolveFamily(h, baseId) === "mistral5";
  const id = multi ? `${ep.tag}/${baseId}` : baseId;
  const ctxWin =
    typeof h?.max_ctx === "number" && h.max_ctx >= 1024
      ? h.max_ctx
      : ep.fallbackContextWindow || DEFAULT_CONTEXT_WINDOW;
  const maxTokens = Math.min(DEFAULT_MAX_TOKENS, Math.max(2048, Math.floor(ctxWin / 2)));
  const devTag = h?.isa && h?.backend === "tako-agx" ? h.isa : h?.device;
  const devSuffix = devTag ? ` (${devTag})` : "";
  const label = buildModeLabel(h, ep.tag, multi);
  const defaultTitle = isM5 ? "Mistral 5 Nano 95B-A7B" : "Qwen4 35B-A3B";
  const name = ep.displayName || `${defaultTitle} [${h?.backend || "tako"}${devSuffix}]`;

  return {
    type: "chat" as const,
    id,
    name,
    label,
    baseUrl: `${ep.baseRoot}/v1`,
    headers: ep.apiKey ? { Authorization: `Bearer ${ep.apiKey}` } : undefined,
    reasoning: true,
    thinkingLevelMap: isM5 ? MISTRAL5_THINKING_MAP : QWEN4_THINKING_MAP,
    input: ["text" as const],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: ctxWin,
    maxTokens,
    compat: QWEN4_COMPAT,
  };
}

function formatFooterStatus(h: TakoHealth): string {
  const mode = h.hybrid_moe ? "hybrid" : h.mtp ? "MTP" : "S=1";
  const backend = h.backend || "tako";
  const bits: string[] = [`${backend} ${mode}`];
  if (typeof h.last_tok_s === "number" && h.last_tok_s > 0) {
    bits.push(`${h.last_tok_s.toFixed(1)} tok/s`);
  }
  if (
    typeof h.last_prompt_tokens === "number" &&
    h.last_prompt_tokens > 0 &&
    typeof h.last_cached_tokens === "number"
  ) {
    const pct = Math.round((100 * h.last_cached_tokens) / h.last_prompt_tokens);
    bits.push(`cache ${pct}%`);
  }
  return bits.join(" | ");
}

export default async function (pi: ExtensionAPI) {
  const endpoints = parseEndpoints();
  const multi = endpoints.length > 1;
  const endpointByModelId = new Map<string, EndpointSpec>();

  async function discoverModels(signal?: AbortSignal) {
    const results = await Promise.all(
      endpoints.map(async (ep) => ({ ep, health: await fetchTakoHealth(ep, signal) })),
    );
    endpointByModelId.clear();
    const models = results.map(({ ep, health }) => {
      const m = buildModelEntry(ep, health, multi);
      endpointByModelId.set(m.id, ep);
      return m;
    });
    return { models, results };
  }

  const initial = await discoverModels();
  const primary = endpoints[0];

  function registerTakoProvider(models: ReturnType<typeof buildModelEntry>[]) {
    pi.registerProvider("tako", {
      name: "tako (bare-metal)",
      baseUrl: `${primary.baseRoot}/v1`,
      apiKey: primary.apiKey,
      api: "openai-completions",
      models,
      refreshModels: async (context) => {
        const { models: fresh } = await discoverModels(context?.signal);
        return fresh;
      },
    });
  }

  registerTakoProvider(initial.models);

  // Pi appends `<cwd>...</cwd>` as the LAST block of its system prompt, and the Mistral
  // template renders [AVAILABLE_TOOLS] after [/SYSTEM_PROMPT]. A fresh session in another
  // directory therefore diverges just before the tools block and re-prefills ~780 tokens.
  // Moving the cwd block to the head of the first user message keeps system + tools
  // byte-identical across directories, so every fresh session hits the shared prefix.
  // The rewrite is deterministic on every request, so in-session prefixes stay stable.
  // Opt out with TAKO_KEEP_CWD_IN_SYSTEM=1.
  pi.on("before_provider_request", (event, ctx) => {
    const model = ctx?.model;
    if (!model || model.provider !== "tako") return;
    if (process.env.TAKO_KEEP_CWD_IN_SYSTEM === "1") return;
    return moveCwdToFirstUserMessage(event.payload);
  });

  // Pin active Pi session ID to tako's prefix cache slot on every request
  pi.on("before_provider_headers", (event, ctx) => {
    const model = ctx?.model;
    if (!model || model.provider !== "tako") return;
    const sid = ctx?.sessionManager?.getSessionId?.();
    if (typeof sid === "string" && sid.length > 0) {
      event.headers["X-Tako-Session"] = sid;
    }
  });

  async function refreshFooter(ctx: any) {
    const model = ctx?.model;
    if (!model || model.provider !== "tako") {
      ctx?.ui?.setStatus?.("tako", undefined);
      return;
    }
    const ep = endpointByModelId.get(model.id) || primary;
    const health = await fetchTakoHealth(ep);
    if (health && health.status === "ok") {
      if (typeof health.max_ctx === "number" && health.max_ctx >= 1024 && model.contextWindow !== health.max_ctx) {
        model.contextWindow = health.max_ctx;
      }
      ctx?.ui?.setStatus?.("tako", formatFooterStatus(health));
    } else {
      ctx?.ui?.setStatus?.("tako", "tako offline");
    }
  }

  pi.on("session_start", async (_event, ctx) => {
    await refreshFooter(ctx);
  });

  pi.on("turn_end", async (_event, ctx) => {
    await refreshFooter(ctx);
  });

  pi.registerCommand("tako", {
    description: "Inspect bare-metal tako server status and refresh discovered models",
    handler: async (_args, ctx) => {
      const { models, results } = await discoverModels();
      registerTakoProvider(models);
      const activeModel = ctx?.model as any;
      if (activeModel && activeModel.provider === "tako") {
        const match = models.find((m) => m.id === activeModel.id);
        if (match) {
          activeModel.contextWindow = match.contextWindow;
          activeModel.maxTokens = match.maxTokens;
        }
      }
      const lines: string[] = [];
      for (const { ep, health } of results) {
        if (!health) {
          lines.push(`${ep.tag} (${ep.baseRoot}): offline`);
        } else {
          const mode = health.hybrid_moe ? "hybrid" : health.mtp ? "MTP" : "S=1";
          const tokStr =
            typeof health.last_tok_s === "number" && health.last_tok_s > 0
              ? ` | last=${health.last_tok_s.toFixed(1)} tok/s`
              : "";
          const cacheStr =
            typeof health.last_prompt_tokens === "number" && health.last_prompt_tokens > 0
              ? ` | cache=${health.last_cached_tokens ?? 0}/${health.last_prompt_tokens}`
              : "";
          lines.push(
            `${ep.tag} (${ep.baseRoot}): ${health.status ?? "unknown"} | ${health.backend ?? "tako"} | ${health.device ?? "?"} | ${mode} | KV=${health.kv_cache ?? "?"} | max_ctx=${health.max_ctx ?? "?"}${tokStr}${cacheStr}`,
          );
        }
      }
      ctx?.ui?.notify?.(lines.join("\n"), "info");
      await refreshFooter(ctx);
    },
  });
}
