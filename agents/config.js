/**
 * 统一配置：优先读环境变量，其次读同目录 config.json；config.json 默认全部留空。
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const configPath = path.join(path.dirname(fileURLToPath(import.meta.url)), 'config.json');
const fileConfig = fs.existsSync(configPath) ? JSON.parse(fs.readFileSync(configPath, 'utf8')) : {};

function pick(envNames, key, fallback = '') {
    for (const name of envNames) {
        if (process.env[name]) return process.env[name];
    }
    const value = fileConfig[key];
    return value === undefined || value === null || value === '' ? fallback : value;
}

export const config = {
    apiKey: pick(['OPENAI_API_KEY', 'LLM_API_KEY'], 'apiKey'),
    baseURL: pick(['OPENAI_BASE_URL', 'LLM_BASE_URL'], 'baseURL'),
    model: pick(['OPENAI_MODEL', 'LLM_MODEL'], 'model'),
    temperature: pick(['LLM_TEMPERATURE'], 'temperature'),
    embeddingModel: pick(['EMBEDDING_MODEL'], 'embeddingModel', 'text-embedding-3-small'),
    maxSteps: Number(pick(['AGENT_MAX_STEPS'], 'maxSteps', 20)),
    hitlDecision: pick(['HITL_DECISION'], 'hitlDecision')
};

export function assertConfig() {
    if (!config.apiKey || !config.model) {
        throw new Error('请先在 agents/config.json 填写 apiKey 和 model，或设置 OPENAI_API_KEY / OPENAI_MODEL 环境变量。');
    }
}
