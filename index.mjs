import fs from "node:fs";

function loadEnvFile(path) {
  const content = fs.readFileSync(path, "utf8");
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const idx = line.indexOf("=");
    if (idx === -1) continue;

    const key = line.slice(0, idx).trim();
    const value = line.slice(idx + 1).trim();
    if (!(key in process.env)) {
      process.env[key] = value;
    }
  }
}

if (fs.existsSync("./.env")) {
  loadEnvFile("./.env");
} else if (fs.existsSync("./env")) {
  loadEnvFile("./env");
}

if (!process.env.LANGCHAIN_API_KEY && process.env.LANGSMITH_API_KEY) {
  process.env.LANGCHAIN_API_KEY = process.env.LANGSMITH_API_KEY;
}
if (!process.env.LANGCHAIN_ENDPOINT && process.env.LANGSMITH_ENDPOINT) {
  process.env.LANGCHAIN_ENDPOINT = process.env.LANGSMITH_ENDPOINT;
}
if (!process.env.LANGCHAIN_PROJECT && process.env.LANGSMITH_PROJECT) {
  process.env.LANGCHAIN_PROJECT = process.env.LANGSMITH_PROJECT;
}
if (!process.env.LANGCHAIN_TRACING_V2 && process.env.LANGSMITH_TRACING) {
  process.env.LANGCHAIN_TRACING_V2 = process.env.LANGSMITH_TRACING;
}

if (!process.env.GROQ_API_KEY) {
  throw new Error(
    "GROQ_API_KEY nao encontrado. Defina no PowerShell ($env:GROQ_API_KEY=...) ou no arquivo ./env/.env."
  );
}

const { createAgent, tool } = await import("langchain");
const { ChatOpenAI } = await import("@langchain/openai");
const { z } = await import("zod");

const getWeather = tool(({ city }) => `It's always sunny in ${city}!`, {
  name: "get_weather",
  description: "Get the weather for a given city",
  schema: z.object({
    city: z.string().describe("The city to get the weather for"),
  }),
});

const groqModel = process.env.GROQ_MODEL || "llama-3.3-70b-versatile";

const llm = new ChatOpenAI({
  model: groqModel,
  apiKey: process.env.GROQ_API_KEY,
  timeout: 40_000,
  configuration: {
    baseURL: "https://api.groq.com/openai/v1",
  },
});

const agent = createAgent({
  model: llm,
  tools: [getWeather],
  systemPrompt:
    "Voce e um assistente. Se precisar do clima, chame a ferramenta get_weather no maximo UMA vez e depois responda ao usuario e finalize.",
});

const abortController = new AbortController();
const timeoutId = setTimeout(() => abortController.abort(), 40_000);

try {
  const result = await agent.invoke(
    {
      messages: [{ role: "user", content: "What's the weather in San Francisco?" }],
    },
    {
      recursionLimit: 10,
      signal: abortController.signal,
    }
  );

  console.log(result.messages.at(-1)?.content ?? result);
} catch (err) {
  if (err && typeof err === "object" && "name" in err && err.name === "AbortError") {
    console.error("Timeout: execucao cancelada apos 40 segundos.");
  } else {
    throw err;
  }
} finally {
  clearTimeout(timeoutId);
}
