/**
 * 公共工厂：按配置创建 ChatOpenAI / OpenAIEmbeddings，避免每个 Agent 重复样板代码。
 * 兼容 OpenAI 协议的第三方服务只需配置 baseURL 与 model。
 */
import { pathToFileURL } from 'node:url';
import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai';
import { config, assertConfig } from './config.js';

export { config };

export const isMain = metaUrl => Boolean(process.argv[1]) && metaUrl === pathToFileURL(process.argv[1]).href;

function parseTemperature() {
    const value = config.temperature;
    return value === '' || value === null || value === undefined ? undefined : Number(value);
}

function commonOptions() {
    const temperature = parseTemperature();
    return {
        apiKey: config.apiKey,
        ...(config.baseURL ? { configuration: { baseURL: config.baseURL } } : {}),
        ...(temperature !== undefined ? { temperature } : {})
    };
}

export function createChatModel(overrides = {}) {
    assertConfig();
    return new ChatOpenAI({ ...commonOptions(), model: config.model, ...overrides });
}

export function createEmbeddings(overrides = {}) {
    assertConfig();
    return new OpenAIEmbeddings({ ...commonOptions(), model: config.embeddingModel, ...overrides });
}

// 统一注入 Agent 运行配置（最大步数、会话 thread_id）
export function invokeConfig(threadId) {
    return {
        recursionLimit: config.maxSteps,
        ...(threadId ? { configurable: { thread_id: threadId } } : {})
    };
}

export function lastText(result) {
    const message = result?.messages?.at(-1);
    if (!message) return '';
    return typeof message.content === 'string' ? message.content : JSON.stringify(message.content);
}

export function printResult(title, result) {
    console.log(`\n=== ${title} ===`);
    console.log(lastText(result));
}
