/**
 * Skill Library：技能以 LangChain tool 注册，Agent 先列举技能再调用；调用结果沉淀为统计信息供复用排序。
 * 运行：cd agents && npm run skill
 */
import { createAgent, tool } from 'langchain';
import * as z from 'zod';
import { createChatModel, invokeConfig, isMain, lastText } from './llm.js';

const registry = new Map(); // name -> { description, calls, successes }

// 统一包装：记录调用次数与成功次数，实现“成功后沉淀复用”
function registerSkill(name, description, run, schema) {
    const wrapped = tool(async args => {
        const stat = registry.get(name);
        try {
            const result = await run(args);
            stat.successes++;
            return result;
        } catch (error) {
            return `技能执行失败：${error.message}`;
        } finally {
            stat.calls++;
        }
    }, { name, description, schema });
    registry.set(name, { description, calls: 0, successes: 0 });
    return wrapped;
}

const generateUnitTest = registerSkill(
    'generate_unit_test', '生成某个函数的单元测试代码',
    async ({ fnName }) => `test('${fnName}', () => expect(${fnName}()).toBeDefined())`,
    z.object({ fnName: z.string().describe('函数名') })
);

const formatCode = registerSkill(
    'format_code', '格式化代码，统一缩进与分号',
    async ({ code }) => `${code.trim()}\n// 已格式化`,
    z.object({ code: z.string().describe('待格式化代码') })
);

const apiDocs = registerSkill(
    'api_docs', '根据接口定义生成 API 文档',
    async ({ api }) => `# ${api} API\n> 自动生成`,
    z.object({ api: z.string().describe('接口名称') })
);

const listSkills = tool(
    async () => [...registry.entries()].map(([name, stat]) => `- ${name}：${stat.description}（成功 ${stat.successes}/${stat.calls} 次）`).join('\n'),
    { name: 'list_skills', description: '列出技能库中所有可复用技能及其历史成功率', schema: z.object({}) }
);

const agent = createAgent({
    model: createChatModel(),
    tools: [listSkills, generateUnitTest, formatCode, apiDocs],
    systemPrompt: '你是技能库 Agent。遇到任务先调用 list_skills 了解可用技能，再调用最匹配的技能完成；优先选择历史成功率高的技能。'
});

export async function runSkillLibrary(question = '帮我为 calculateTotal 生成单元测试') {
    return lastText(await agent.invoke({ messages: [{ role: 'user', content: question }] }, invokeConfig()));
}

if (isMain(import.meta.url)) {
    console.log('\n=== Skill Library Agent ===');
    console.log(await runSkillLibrary());
    console.log('\n调用统计:', JSON.stringify(Object.fromEntries(registry)));
}
