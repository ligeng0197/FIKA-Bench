#!/usr/bin/env node

import fs from "node:fs/promises";
import path from "node:path";
import { createHash } from "node:crypto";
import { fileURLToPath, pathToFileURL } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const DATASET_PROMPTS = {
  Flowers102:
    "Identify the fine-grained flower category shown in this image. First inspect the image yourself. If you are not highly confident in one exact class from the image alone, use as few tools or skills as necessary to gather evidence before answering instead of guessing. Prefer the provided search tools or installed search skills instead of manually constructing search-engine URLs. If a fetch attempt is blocked or fails, do not repeat the same URL. Answer with the specific flower category name only.",
  Food101:
    "Identify the fine-grained food dish shown in this image. First inspect the image yourself. If you are not highly confident in one exact class from the image alone, use as few tools or skills as necessary to gather evidence before answering instead of guessing. Prefer the provided search tools or installed search skills instead of manually constructing search-engine URLs. If a fetch attempt is blocked or fails, do not repeat the same URL. Answer with the specific dish name only.",
  FGVC_aircraft:
    "Identify the aircraft variant shown in this image. First inspect the image yourself. If you are not highly confident in one exact class from the image alone, use as few tools or skills as necessary to gather evidence before answering instead of guessing. Prefer the provided search tools or installed search skills instead of manually constructing search-engine URLs. If a fetch attempt is blocked or fails, do not repeat the same URL. Answer with the specific aircraft variant name only.",
  StanfordDogs:
    "Identify the dog breed shown in this image. First inspect the image yourself. If you are not highly confident in one exact class from the image alone, use as few tools or skills as necessary to gather evidence before answering instead of guessing. Prefer the provided search tools or installed search skills instead of manually constructing search-engine URLs. If a fetch attempt is blocked or fails, do not repeat the same URL. Answer with the specific breed name only.",
  StanfordCars:
    "Identify the car make, model, body style, and year shown in this image. First inspect the image yourself. If you are not highly confident in one exact class from the image alone, use as few tools or skills as necessary to gather evidence before answering instead of guessing. Prefer the provided search tools or installed search skills instead of manually constructing search-engine URLs. If a fetch attempt is blocked or fails, do not repeat the same URL. Answer with the specific car category name only.",
  VegFru:
    "Identify the fine-grained fruit or vegetable category shown in this image. First inspect the image yourself. If you are not highly confident in one exact class from the image alone, use as few tools or skills as necessary to gather evidence before answering instead of guessing. Prefer the provided search tools or installed search skills instead of manually constructing search-engine URLs. If a fetch attempt is blocked or fails, do not repeat the same URL. Answer with the specific category name only.",
};

function parseArgs(argv) {
  const args = {
    manifest: path.join(REPO_ROOT, "data/agent_manifest.jsonl"),
    outputDir: path.join(REPO_ROOT, "results/openclaw_run"),
    config: path.join(REPO_ROOT, "configs/openclaw.example.json"),
    workspace: path.join(REPO_ROOT, "workspaces/openclaw"),
    mode: "general",
    skills: "local-web-search,reverse-image-search",
    disableTools: false,
    timeoutMs: 240000,
    concurrency: 4,
    limit: 0,
    maxToolSteps: 20,
    rateLimitRetries: 3,
    rateLimitRetryDelayMs: 60000,
    emptyPredictionRetries: 2,
    emptyPredictionRetryDelayMs: 5000,
    sharedSessionKey: "",
    sharedSessionFile: "",
    openclawDist: process.env.OPENCLAW_DIST ?? "",
    noPreflight: false,
  };

  for (let i = 2; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === "--manifest" && next) {
      args.manifest = next;
      i += 1;
    } else if (arg === "--output-dir" && next) {
      args.outputDir = next;
      i += 1;
    } else if (arg === "--config" && next) {
      args.config = next;
      i += 1;
    } else if (arg === "--workspace" && next) {
      args.workspace = next;
      i += 1;
    } else if (arg === "--mode" && next) {
      args.mode = next;
      i += 1;
    } else if (arg === "--skills" && next) {
      args.skills = next;
      i += 1;
    } else if (arg === "--disable-tools") {
      args.disableTools = true;
    } else if (arg === "--timeout-ms" && next) {
      args.timeoutMs = Number(next);
      i += 1;
    } else if (arg === "--concurrency" && next) {
      args.concurrency = Number(next);
      i += 1;
    } else if (arg === "--limit" && next) {
      args.limit = Number(next);
      i += 1;
    } else if (arg === "--max-tool-steps" && next) {
      args.maxToolSteps = Number(next);
      i += 1;
    } else if (arg === "--rate-limit-retries" && next) {
      args.rateLimitRetries = Number(next);
      i += 1;
    } else if (arg === "--rate-limit-retry-delay-ms" && next) {
      args.rateLimitRetryDelayMs = Number(next);
      i += 1;
    } else if (arg === "--empty-prediction-retries" && next) {
      args.emptyPredictionRetries = Number(next);
      i += 1;
    } else if (arg === "--empty-prediction-retry-delay-ms" && next) {
      args.emptyPredictionRetryDelayMs = Number(next);
      i += 1;
    } else if (arg === "--shared-session-key" && next) {
      args.sharedSessionKey = next;
      i += 1;
    } else if (arg === "--shared-session-file" && next) {
      args.sharedSessionFile = next;
      i += 1;
    } else if (arg === "--openclaw-dist" && next) {
      args.openclawDist = next;
      i += 1;
    } else if (arg === "--no-preflight") {
      args.noPreflight = true;
    } else {
      throw new Error(`unknown or incomplete arg: ${arg}`);
    }
  }

  return args;
}

async function readJson(filePath) {
  return JSON.parse(await fs.readFile(filePath, "utf-8"));
}

async function readJsonl(filePath) {
  const text = await fs.readFile(filePath, "utf-8");
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => JSON.parse(line));
}

async function appendJsonl(filePath, row) {
  await fs.appendFile(filePath, `${JSON.stringify(row)}\n`, "utf-8");
}

async function ensureDir(dirPath) {
  await fs.mkdir(dirPath, { recursive: true });
}

function sleep(ms) {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function isRateLimitError(message) {
  return /rate limit|too many requests|429/i.test(String(message ?? ""));
}

function isRetriablePayloadError(message) {
  return /payloaderror/i.test(String(message ?? ""));
}

async function pathExists(targetPath) {
  try {
    await fs.access(targetPath);
    return true;
  } catch {
    return false;
  }
}

async function seedAuthProfiles(agentDir) {
  const target = path.join(agentDir, "auth-profiles.json");
  if (await pathExists(target)) {
    return false;
  }
  const source = path.join(process.env.HOME ?? ".", ".openclaw", "agents", "main", "agent", "auth-profiles.json");
  if (!(await pathExists(source))) {
    return false;
  }
  await fs.copyFile(source, target);
  return true;
}

function sanitizeId(value) {
  return value.replace(/[^A-Za-z0-9._-]+/g, "_");
}

function stableOpaqueImageStem(value) {
  return `img_${createHash("sha1").update(String(value)).digest("hex").slice(0, 16)}`;
}

function resolvePrompt(dataset) {
  return (
    DATASET_PROMPTS[dataset] ??
    "Identify the fine-grained category shown in this image. First inspect the image yourself. If you are not highly confident in one exact class from the image alone, use as few tools or skills as necessary to gather evidence before answering instead of guessing. Prefer the provided search tools or installed search skills instead of manually constructing search-engine URLs. If a fetch attempt is blocked or fails, do not repeat the same URL. Answer with the specific category name only."
  );
}

function buildPrompt({
  sample,
  visibleTools,
  stagedImagePath,
  needsImageToolPath = false,
  enabledSkills = [],
}) {
  const question = String(sample.question ?? "").trim();
  if (question) {
    const needsLocalImagePath =
      Boolean(stagedImagePath) &&
      (needsImageToolPath ||
        (visibleTools.includes("exec") && enabledSkills.includes("reverse-image-search")));
    const lines = [
      "Question:",
      question,
      "",
    ];
    if (needsLocalImagePath) {
      lines.push(
        `Image path for tools: \`${stagedImagePath}\`.`,
        needsImageToolPath
          ? "Use the image tool on this path to inspect the image."
          : "Use this path only when a tool or skill requires a local image path.",
        "The staged filename is an opaque temporary artifact and contains no dataset or class information.",
        "",
      );
    }
    lines.push("Return only the answer. The answer should be as specific as possible.");
    return lines.join("\n");
  }
  const base = resolvePrompt(sample.dataset);
  const instructions = [];
  const shouldExposeStagedPath =
    stagedImagePath && (visibleTools.includes("image") || visibleTools.includes("exec"));
  if (shouldExposeStagedPath) {
    instructions.push(`Current sample image path in workspace, copy exactly: \`${stagedImagePath}\``);
    instructions.push("The staged filename is an opaque temporary artifact and contains no dataset or class information. Do not infer labels from the path.");
  }
  if (stagedImagePath && visibleTools.includes("image")) {
    instructions.push(
      "The primary model may not see the attached image natively. Use the image tool on the exact path above first. Do not rewrite, expand, translate, or guess any part of that path.",
    );
    instructions.push(
      `Recommended first call: image(prompt="Identify the fine-grained category in this image as precisely as possible.", image="${stagedImagePath}")`,
    );
    instructions.push(
      "If an image call fails because the path is not found or not allowed, retry once with the exact path shown above before using any search skill.",
    );
  }
  instructions.push(
    "You must send a final visible answer after any tool use. The final visible answer must contain the category name only; do not leave the answer only in thinking.",
  );
  if (visibleTools.includes("exec")) {
    instructions.push(
      "Use exec only if image, read, web_fetch, and the installed skills are insufficient. Do not guess image filenames when an exact path is already provided.",
    );
  }
  if (visibleTools.includes("web_fetch")) {
    instructions.push(
      "Direct Google search result URLs are blocked in this runtime. Use the installed search skills or fetch specific non-Google pages instead.",
    );
  }
  if (instructions.length === 0) {
    return base;
  }
  return `${base}\n\nAdditional runtime instructions:\n- ${instructions.join("\n- ")}`;
}

function inferMime(imagePath) {
  const lower = imagePath.toLowerCase();
  if (lower.endsWith(".png")) return "image/png";
  if (lower.endsWith(".webp")) return "image/webp";
  if (lower.endsWith(".gif")) return "image/gif";
  return "image/jpeg";
}

async function discoverFunction(modulePath, functionName) {
  const mod = await import(pathToFileURL(modulePath).href);
  for (const value of Object.values(mod)) {
    if (typeof value === "function" && value.name === functionName) {
      return value;
    }
  }
  throw new Error(`function ${functionName} not found in ${modulePath}`);
}

async function discoverFunctionInModules(modulePaths, functionName) {
  const errors = [];
  for (const modulePath of modulePaths) {
    try {
      return await discoverFunction(modulePath, functionName);
    } catch (error) {
      errors.push(error instanceof Error ? error.message : String(error));
    }
  }
  throw new Error(`function ${functionName} not found in any candidate module: ${errors.join(" | ")}`);
}

async function loadOpenClawApis(distDir) {
  const files = await fs.readdir(distDir);
  const authModules = files
    .filter((name) => name.startsWith("auth-profiles-") && name.endsWith(".js"))
    .map((name) => path.join(distDir, name))
    .sort();
  const skillsModule = files.find((name) => name.startsWith("skills-") && name.endsWith(".js"));
  if (authModules.length === 0 || !skillsModule) {
    throw new Error(`failed to locate auth/skills modules in ${distDir}. Pass --openclaw-dist or set OPENCLAW_DIST.`);
  }
  return {
    runEmbeddedPiAgent: await discoverFunctionInModules(authModules, "runEmbeddedPiAgent"),
    abortEmbeddedPiRun: await discoverFunctionInModules(authModules, "abortEmbeddedPiRun"),
    waitForEmbeddedPiRunEnd: await discoverFunctionInModules(authModules, "waitForEmbeddedPiRunEnd"),
    buildWorkspaceSkillSnapshot: await discoverFunction(
      path.join(distDir, skillsModule),
      "buildWorkspaceSkillSnapshot",
    ),
  };
}

function normalizeLabel(text) {
  return String(text ?? "")
    .trim()
    .toLowerCase()
    .replace(/[_/\\-]+/g, " ")
    .replace(/[^a-z0-9 ]+/g, "")
    .replace(/\b(the|a|an)\b/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function firstTextPayload(payloads) {
  const first = Array.isArray(payloads) && payloads.length > 0 ? payloads[0] : {};
  return typeof first?.text === "string" ? first.text : "";
}

function payloadErrorMessage(payloads) {
  if (!Array.isArray(payloads)) {
    return null;
  }
  for (const payload of payloads) {
    const text = typeof payload?.text === "string" ? payload.text.trim() : "";
    if (payload?.isError) {
      return `PayloadError: ${text || "payload marked isError"}`;
    }
  }
  const text = firstTextPayload(payloads).trim();
  if (/^⚠️/.test(text) || /API rate limit reached|web fetch.*failed/i.test(text)) {
    return `PayloadError: ${text.slice(0, 500)}`;
  }
  return null;
}


function splitProviderModel(raw) {
  const value = String(raw ?? "").trim();
  const slash = value.indexOf("/");
  if (slash <= 0 || slash === value.length - 1) {
    throw new Error(`invalid provider/model value: ${value}`);
  }
  return {
    provider: value.slice(0, slash),
    model: value.slice(slash + 1),
  };
}

function modelSupportsImages(config, provider, model) {
  const models = config?.models?.providers?.[provider]?.models;
  if (!Array.isArray(models)) {
    return false;
  }
  const entry = models.find((item) => item?.id === model);
  return Array.isArray(entry?.input) && entry.input.includes("image");
}

async function preflightOpenAIProvider(config, provider, model) {
  const providerConfig = config?.models?.providers?.[provider];
  const baseUrl = String(providerConfig?.baseUrl ?? "").replace(/\/+$/, "");
  if (!baseUrl) {
    throw new Error(`missing baseUrl for provider ${provider}`);
  }
  const apiKey = String(providerConfig?.apiKey ?? "EMPTY");
  let response;
  try {
    response = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model,
        messages: [{ role: "user", content: "Reply with OK." }],
        temperature: 0,
        max_tokens: 16,
      }),
      signal: AbortSignal.timeout(60000),
    });
  } catch (error) {
    const message = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
    throw new Error(`provider preflight failed for ${provider}/${model} at ${baseUrl}: ${message}`);
  }
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new Error(
      `provider preflight failed for ${provider}/${model}: status=${response.status} ${text.slice(0, 500)}`,
    );
  }
}

function resolveSampleImagePath(sampleImagePath, baseCwd) {
  if (path.isAbsolute(sampleImagePath)) {
    return sampleImagePath;
  }
  return path.resolve(baseCwd, sampleImagePath);
}

async function stageSampleImage(sampleImagePath, workspaceDir, safeId, baseCwd) {
  const resolvedSourcePath = resolveSampleImagePath(sampleImagePath, baseCwd);
  const ext = path.extname(resolvedSourcePath).trim() || ".jpg";
  const stagedDir = path.join(workspaceDir, "_inputs");
  await ensureDir(stagedDir);
  const stagedPath = path.join(stagedDir, `${stableOpaqueImageStem(safeId)}${ext}`);
  await fs.copyFile(resolvedSourcePath, stagedPath);
  return {
    stagedPath,
    resolvedSourcePath,
  };
}

function workspaceRelativeToolPath(workspaceDir, targetPath) {
  const relativePath = path.relative(workspaceDir, targetPath);
  if (relativePath && !relativePath.startsWith("..") && !path.isAbsolute(relativePath)) {
    return relativePath;
  }
  return targetPath;
}

async function runOne({
  sample,
  args,
  config,
  visibleTools,
  resolvedPrimaryModel,
  resolvedImageModel,
  agentDir,
  runEmbeddedPiAgent,
  abortEmbeddedPiRun,
  waitForEmbeddedPiRunEnd,
  skillSnapshot,
  outputDir,
  attempt = 0,
}) {
  const traceDir = path.join(outputDir, "traces");
  const sessionDir = path.join(outputDir, "sessions");
  await ensureDir(traceDir);
  await ensureDir(sessionDir);

  const safeId = sanitizeId(sample.sample_id);
  const { stagedPath: stagedImagePath, resolvedSourcePath } = await stageSampleImage(
    sample.image_path,
    args.workspace,
    safeId,
    args.baseCwd,
  );
  const stagedImageToolPath = workspaceRelativeToolPath(args.workspace, stagedImagePath);
  const imageBuffer = await fs.readFile(resolvedSourcePath);
  const image = {
    type: "image",
    data: imageBuffer.toString("base64"),
    mimeType: inferMime(resolvedSourcePath),
  };
  const attemptSuffix = attempt > 0 ? `_retry${attempt}` : "";
  const sharedSessionKey = String(args.sharedSessionKey ?? "").trim();
  const sessionKey = sharedSessionKey || `${args.mode}:${safeId}`;
  const sessionFile = sharedSessionKey
    ? (String(args.sharedSessionFile ?? "").trim() || path.join(sessionDir, `${sanitizeId(sharedSessionKey)}.jsonl`))
    : path.join(sessionDir, `${safeId}${attemptSuffix}.jsonl`);
  const events = [];
  const toolPayloads = [];
  const started = Date.now();
  const sessionId = `${args.mode}-${safeId}${attemptSuffix}`;
  const prompt = buildPrompt({
    sample,
    visibleTools,
    stagedImagePath: stagedImageToolPath,
    needsImageToolPath:
      visibleTools.includes("image") &&
      !modelSupportsImages(config, resolvedPrimaryModel.provider, resolvedPrimaryModel.model),
    enabledSkills: skillSnapshot.skills.map((item) => item.name),
  });
  let toolSteps = 0;
  let stepLimitReached = false;
  let abortRequested = false;

  try {
    const result = await runEmbeddedPiAgent({
      sessionId,
      sessionKey,
      agentId: "main",
      agentDir,
      sessionFile,
      workspaceDir: args.workspace,
      config,
      prompt,
      images: [image],
      skillsSnapshot: skillSnapshot,
      timeoutMs: args.timeoutMs,
      runId: `${Date.now()}-${safeId}${attemptSuffix}`,
      provider: resolvedPrimaryModel.provider,
      model: resolvedPrimaryModel.model,
      disableTools: args.disableTools,
      onAgentEvent: (evt) => {
        events.push({ t_ms: Date.now() - started, ...evt });
        if (
          !abortRequested &&
          args.maxToolSteps > 0 &&
          evt?.stream === "tool" &&
          evt?.data?.phase === "start"
        ) {
          toolSteps += 1;
          if (toolSteps >= args.maxToolSteps) {
            stepLimitReached = true;
            abortRequested = true;
            const aborted = abortEmbeddedPiRun(sessionId);
            events.push({
              t_ms: Date.now() - started,
              stream: "control",
              data: {
                phase: "abort",
                reason: "max_tool_steps_reached",
                maxToolSteps: args.maxToolSteps,
                toolSteps,
                aborted,
              },
            });
            void waitForEmbeddedPiRunEnd(sessionId, 5000).catch(() => {});
          }
        }
      },
      onToolResult: (payload) => {
        toolPayloads.push({ t_ms: Date.now() - started, payload });
      },
    });

    const payloadError = payloadErrorMessage(result.payloads);
    const prediction = payloadError ? "" : firstTextPayload(result.payloads).trim();
    const record = {
      sample_id: sample.sample_id,
      dataset: sample.dataset,
      class_id: sample.class_id,
      class_name: sample.class_name,
      ground_truth: sample.ground_truth ?? sample.class_name,
      image_path: sample.image_path,
      resolved_image_path: resolvedSourcePath,
      source_id: sample.source_id ?? "",
      prompt,
      prediction,
      raw_response: JSON.stringify(result.payloads ?? []),
      exact_match: normalizeLabel(prediction) === normalizeLabel(sample.class_name),
      latency_sec: Number(((Date.now() - started) / 1000).toFixed(4)),
      model: `openclaw/${resolvedPrimaryModel.provider}/${resolvedPrimaryModel.model}`,
      image_model: resolvedImageModel
        ? `${resolvedImageModel.provider}/${resolvedImageModel.model}`
        : "",
      error: payloadError,
      condition: args.mode,
      enabled_skills: skillSnapshot.skills.map((item) => item.name),
      visible_tools: visibleTools,
      workspace_dir: args.workspace,
      staged_image_path: stagedImagePath,
      staged_image_tool_path: stagedImageToolPath,
      config_path: args.config,
      session_key: sessionKey,
      session_file: sessionFile,
      disable_tools: args.disableTools,
      system_prompt_chars: result.meta?.systemPromptReport?.systemPrompt?.chars ?? null,
      tool_events: events.length,
      tool_steps: toolSteps,
      max_tool_steps: args.maxToolSteps,
      step_limit_reached: stepLimitReached,
      tool_payloads: toolPayloads.length,
      attempt,
    };

    const trace = {
      sample,
      condition: args.mode,
      enabled_skills: skillSnapshot.skills.map((item) => item.name),
      visible_tools: visibleTools,
      workspace_dir: args.workspace,
      staged_image_path: stagedImagePath,
      staged_image_tool_path: stagedImageToolPath,
      config_path: args.config,
      session_key: sessionKey,
      primary_model: `${resolvedPrimaryModel.provider}/${resolvedPrimaryModel.model}`,
      image_model: resolvedImageModel
        ? `${resolvedImageModel.provider}/${resolvedImageModel.model}`
        : "",
      disable_tools: args.disableTools,
      tool_steps: toolSteps,
      max_tool_steps: args.maxToolSteps,
      step_limit_reached: stepLimitReached,
      prompt,
      result,
      agent_events: events,
      tool_payloads: toolPayloads,
      session_file: sessionFile,
    };
    await fs.writeFile(path.join(traceDir, `${safeId}${attemptSuffix}.json`), JSON.stringify(trace), "utf-8");
    return record;
  } catch (error) {
    const message = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
    const record = {
      sample_id: sample.sample_id,
      dataset: sample.dataset,
      class_id: sample.class_id,
      class_name: sample.class_name,
      ground_truth: sample.ground_truth ?? sample.class_name,
      image_path: sample.image_path,
      resolved_image_path: resolvedSourcePath,
      source_id: sample.source_id ?? "",
      prompt,
      prediction: "",
      raw_response: "",
      exact_match: false,
      latency_sec: Number(((Date.now() - started) / 1000).toFixed(4)),
      model: `openclaw/${resolvedPrimaryModel.provider}/${resolvedPrimaryModel.model}`,
      image_model: resolvedImageModel
        ? `${resolvedImageModel.provider}/${resolvedImageModel.model}`
        : "",
      error: message,
      condition: args.mode,
      enabled_skills: skillSnapshot.skills.map((item) => item.name),
      visible_tools: visibleTools,
      workspace_dir: args.workspace,
      staged_image_path: stagedImagePath,
      staged_image_tool_path: stagedImageToolPath,
      config_path: args.config,
      session_key: sessionKey,
      session_file: sessionFile,
      disable_tools: args.disableTools,
      system_prompt_chars: null,
      tool_events: events.length,
      tool_steps: toolSteps,
      max_tool_steps: args.maxToolSteps,
      step_limit_reached: stepLimitReached,
      tool_payloads: toolPayloads.length,
      attempt,
    };
    const trace = {
      sample,
      condition: args.mode,
      enabled_skills: skillSnapshot.skills.map((item) => item.name),
      visible_tools: visibleTools,
      workspace_dir: args.workspace,
      staged_image_path: stagedImagePath,
      staged_image_tool_path: stagedImageToolPath,
      config_path: args.config,
      session_key: sessionKey,
      primary_model: `${resolvedPrimaryModel.provider}/${resolvedPrimaryModel.model}`,
      image_model: resolvedImageModel
        ? `${resolvedImageModel.provider}/${resolvedImageModel.model}`
        : "",
      disable_tools: args.disableTools,
      tool_steps: toolSteps,
      max_tool_steps: args.maxToolSteps,
      step_limit_reached: stepLimitReached,
      prompt,
      error: message,
      agent_events: events,
      tool_payloads: toolPayloads,
      session_file: sessionFile,
    };
    await fs.writeFile(path.join(traceDir, `${safeId}${attemptSuffix}.json`), JSON.stringify(trace), "utf-8");
    return record;
  }
}

async function buildUnhandledSampleErrorRecord({
  sample,
  args,
  visibleTools,
  resolvedPrimaryModel,
  resolvedImageModel,
  skillSnapshot,
  outputDir,
  attempt = 0,
  error,
}) {
  const safeId = sanitizeId(sample.sample_id);
  const attemptSuffix = attempt > 0 ? `_retry${attempt}` : "";
  const message = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
  const traceDir = path.join(outputDir, "traces");
  await ensureDir(traceDir);
  const record = {
    sample_id: sample.sample_id,
    dataset: sample.dataset,
    class_id: sample.class_id,
    class_name: sample.class_name,
    ground_truth: sample.ground_truth ?? sample.class_name,
    image_path: sample.image_path,
    resolved_image_path: "",
    source_id: sample.source_id ?? "",
    prompt: "",
    prediction: "",
    raw_response: "",
    exact_match: false,
    latency_sec: 0,
    model: `openclaw/${resolvedPrimaryModel.provider}/${resolvedPrimaryModel.model}`,
    image_model: resolvedImageModel
      ? `${resolvedImageModel.provider}/${resolvedImageModel.model}`
      : "",
    error: message,
    condition: args.mode,
    enabled_skills: skillSnapshot.skills.map((item) => item.name),
    visible_tools: visibleTools,
    workspace_dir: args.workspace,
    staged_image_path: "",
    staged_image_tool_path: "",
    config_path: args.config,
    session_key: `${args.mode}:${safeId}`,
    session_file: "",
    disable_tools: args.disableTools,
    system_prompt_chars: null,
    tool_events: 0,
    tool_steps: 0,
    max_tool_steps: args.maxToolSteps,
    step_limit_reached: false,
    tool_payloads: 0,
    attempt,
  };
  const trace = {
    sample,
    condition: args.mode,
    enabled_skills: skillSnapshot.skills.map((item) => item.name),
    visible_tools: visibleTools,
    workspace_dir: args.workspace,
    config_path: args.config,
    primary_model: `${resolvedPrimaryModel.provider}/${resolvedPrimaryModel.model}`,
    image_model: resolvedImageModel
      ? `${resolvedImageModel.provider}/${resolvedImageModel.model}`
      : "",
    disable_tools: args.disableTools,
    error: message,
  };
  await fs.writeFile(path.join(traceDir, `${safeId}${attemptSuffix}.json`), JSON.stringify(trace), "utf-8");
  return record;
}

async function main() {
  const args = parseArgs(process.argv);
  args.baseCwd = process.cwd();
  const stateDir = path.join(args.outputDir, "state");
  process.env.OPENCLAW_CONFIG_PATH = args.config;
  process.env.OPENCLAW_STATE_DIR = stateDir;

  const config = await readJson(args.config);
  const visibleTools = Array.isArray(config?.tools?.allow) ? config.tools.allow : [];
  const resolvedPrimaryModel = splitProviderModel(config?.agents?.defaults?.model?.primary);
  const imageModelPrimary = config?.agents?.defaults?.imageModel?.primary;
  const resolvedImageModel = imageModelPrimary ? splitProviderModel(imageModelPrimary) : null;
  if (!args.noPreflight) {
    await preflightOpenAIProvider(config, resolvedPrimaryModel.provider, resolvedPrimaryModel.model);
    if (
      resolvedImageModel &&
      (resolvedImageModel.provider !== resolvedPrimaryModel.provider ||
        resolvedImageModel.model !== resolvedPrimaryModel.model)
    ) {
      await preflightOpenAIProvider(config, resolvedImageModel.provider, resolvedImageModel.model);
    }
  }
  const {
    runEmbeddedPiAgent,
    abortEmbeddedPiRun,
    waitForEmbeddedPiRunEnd,
    buildWorkspaceSkillSnapshot,
  } = await loadOpenClawApis(args.openclawDist);
  const allManifest = await readJsonl(args.manifest);
  const manifest = args.limit > 0 ? allManifest.slice(0, args.limit) : allManifest;
  const outputDir = args.outputDir;
  const resultsFile = path.join(outputDir, "results.jsonl");
  const enabledSkillNames = args.skills
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);

  await ensureDir(outputDir);
  await ensureDir(args.workspace);
  await ensureDir(stateDir);
  const runAgentDir = path.join(stateDir, "agents", "main", "agent");
  await ensureDir(runAgentDir);
  const seededAuthProfiles = await seedAuthProfiles(runAgentDir);
  await fs.writeFile(path.join(outputDir, "effective_config.json"), JSON.stringify(config, null, 2), "utf-8");

  const completed = new Set();
  try {
    for (const row of await readJsonl(resultsFile)) {
      completed.add(row.sample_id);
    }
  } catch {
    // ignore missing results file
  }

  const skillSnapshot = buildWorkspaceSkillSnapshot(args.workspace, {
    config,
    skillFilter: args.mode === "baseline" ? [] : enabledSkillNames,
  });
  await fs.writeFile(
    path.join(outputDir, "skill_snapshot.json"),
    JSON.stringify(skillSnapshot, null, 2),
    "utf-8",
  );
  await fs.writeFile(
    path.join(outputDir, "run_meta.json"),
    JSON.stringify(
      {
        args,
        visibleTools,
        resolvedPrimaryModel,
        resolvedImageModel,
        maxToolSteps: args.maxToolSteps,
        rateLimitRetries: args.rateLimitRetries,
        rateLimitRetryDelayMs: args.rateLimitRetryDelayMs,
        emptyPredictionRetries: args.emptyPredictionRetries,
        emptyPredictionRetryDelayMs: args.emptyPredictionRetryDelayMs,
        seededAuthProfiles,
        enabledSkills: skillSnapshot.skills.map((item) => item.name),
      },
      null,
      2,
    ),
    "utf-8",
  );

  const pending = manifest.filter((sample) => !completed.has(sample.sample_id));
  console.log(
    JSON.stringify({
      manifest: args.manifest,
      outputDir,
      total: manifest.length,
      originalTotal: allManifest.length,
      completed: completed.size,
      pending: pending.length,
      mode: args.mode,
      disableTools: args.disableTools,
      maxToolSteps: args.maxToolSteps,
      rateLimitRetries: args.rateLimitRetries,
      rateLimitRetryDelayMs: args.rateLimitRetryDelayMs,
      emptyPredictionRetries: args.emptyPredictionRetries,
      emptyPredictionRetryDelayMs: args.emptyPredictionRetryDelayMs,
      visibleTools,
      primaryModel: `${resolvedPrimaryModel.provider}/${resolvedPrimaryModel.model}`,
      imageModel: resolvedImageModel
        ? `${resolvedImageModel.provider}/${resolvedImageModel.model}`
        : "",
      seededAuthProfiles,
      enabledSkills: skillSnapshot.skills.map((item) => item.name),
    }),
  );

  let cursor = 0;
  let done = 0;
  let writeQueue = Promise.resolve();
  function enqueueAppend(record) {
    writeQueue = writeQueue.then(() => appendJsonl(resultsFile, record));
    return writeQueue;
  }

  async function worker() {
    while (true) {
      const idx = cursor;
      cursor += 1;
      if (idx >= pending.length) return;
      const sample = pending[idx];
      let record = null;
      let attempt = 0;
      let rateLimitRetriesUsed = 0;
      let emptyPredictionRetriesUsed = 0;
      while (true) {
        try {
          record = await runOne({
            sample,
            args,
            config,
            visibleTools,
            resolvedPrimaryModel,
            resolvedImageModel,
            agentDir: runAgentDir,
            runEmbeddedPiAgent,
            abortEmbeddedPiRun,
            waitForEmbeddedPiRunEnd,
            skillSnapshot,
            outputDir,
            attempt,
          });
        } catch (error) {
          record = await buildUnhandledSampleErrorRecord({
            sample,
            args,
            visibleTools,
            resolvedPrimaryModel,
            resolvedImageModel,
            skillSnapshot,
            outputDir,
            attempt,
            error,
          });
        }
        if (isRateLimitError(record.error) && rateLimitRetriesUsed < args.rateLimitRetries) {
          rateLimitRetriesUsed += 1;
          const delayMs = args.rateLimitRetryDelayMs * rateLimitRetriesUsed;
          console.warn(
            JSON.stringify({
              mode: args.mode,
              sample_id: sample.sample_id,
              retry_reason: "rate_limit",
              attempt,
              next_attempt: attempt + 1,
              delay_ms: delayMs,
            }),
          );
          await sleep(delayMs);
          attempt += 1;
          continue;
        }
        if (isRetriablePayloadError(record.error) && emptyPredictionRetriesUsed < args.emptyPredictionRetries) {
          emptyPredictionRetriesUsed += 1;
          const delayMs = args.emptyPredictionRetryDelayMs * emptyPredictionRetriesUsed;
          console.warn(
            JSON.stringify({
              mode: args.mode,
              sample_id: sample.sample_id,
              retry_reason: "payload_error",
              attempt,
              next_attempt: attempt + 1,
              delay_ms: delayMs,
              error: record.error,
            }),
          );
          await sleep(delayMs);
          attempt += 1;
          continue;
        }
        if (
          !record.error &&
          !String(record.prediction ?? "").trim() &&
          emptyPredictionRetriesUsed < args.emptyPredictionRetries
        ) {
          emptyPredictionRetriesUsed += 1;
          const delayMs = args.emptyPredictionRetryDelayMs * emptyPredictionRetriesUsed;
          console.warn(
            JSON.stringify({
              mode: args.mode,
              sample_id: sample.sample_id,
              retry_reason: "empty_prediction",
              attempt,
              next_attempt: attempt + 1,
              delay_ms: delayMs,
            }),
          );
          await sleep(delayMs);
          attempt += 1;
          continue;
        }
        break;
      }
      record.rate_limit_retries = rateLimitRetriesUsed;
      record.empty_prediction_retries = emptyPredictionRetriesUsed;
      await enqueueAppend(record);
      done += 1;
      if (done % 10 === 0 || done === pending.length) {
        console.log(
          JSON.stringify({
            mode: args.mode,
            done,
            total: pending.length,
            sample_id: record.sample_id,
            error: record.error,
            prediction: record.prediction,
          }),
        );
      }
    }
  }

  const workers = [];
  for (let i = 0; i < Math.max(1, args.concurrency); i += 1) {
    workers.push(worker());
  }
  await Promise.all(workers);
}

main().catch((error) => {
  const message = error instanceof Error ? `${error.name}: ${error.message}` : String(error);
  console.error(message);
  process.exitCode = 1;
});
