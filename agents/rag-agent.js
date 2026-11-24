/**
 * RAG Agent：OpenAIEmbeddings + MemoryVectorStore 建立向量知识库，Agent 通过检索工具获取证据后作答。
 * 运行：cd agents && npm run rag
 */
import { Document } from '@langchain/core/documents';
import { MemoryVectorStore } from '@langchain/classic/vectorstores/memory';
import { createAgent, tool } from 'langchain';
import * as z from 'zod';
import { createChatModel, createEmbeddings, invokeConfig, isMain, printResult } from './llm.js';

// 示例知识库；真实场景换成加载 PDF / 数据库 / 知识库服务
const documents = [
    new Document({ pageContent: '员工每年享有 5 天带薪年假，入职满一年后可使用。', metadata: { source: '员工手册-休假' } }),
    new Document({ pageContent: '报销需在费用发生后 30 天内提交，逾期不予受理。', metadata: { source: '财务制度-报销' } }),
    new Document({ pageContent: '远程办公每周最多申请 2 天，需提前 1 天在 OA 提交。', metadata: { source: '人事制度-远程办公' } })
];

// 索引只建一次，避免每次检索重复请求 Embeddings
let storePromise;
function getStore() {
    if (!storePromise) {
        storePromise = (async () => {
            const store = new MemoryVectorStore(createEmbeddings());
            await store.addDocuments(documents);
            return store;
        })();
    }
    return storePromise;
}

const searchKnowledge = tool(
    async ({ query }) => {
        const store = await getStore();
        const hits = await store.similaritySearch(query, 3);
        if (!hits.length) return '未检索到相关资料';
        return hits.map((doc, i) => `[${i + 1}] 来源：${doc.metadata.source}\n${doc.pageContent}`).join('\n\n');
    },
    {
        name: 'search_knowledge_base',
        description: '检索公司内部制度知识库，返回相关条款及来源',
        schema: z.object({ query: z.string().describe('检索问题或关键词') })
    }
);

const agent = createAgent({
    model: createChatModel(),
    tools: [searchKnowledge],
    systemPrompt: '你是企业制度问答助手。回答前必须先调用 search_knowledge_base；只依据检索到的条款作答并标注来源。检索结果为空时，明确说明知识库中没有相关信息。'
});

export async function runRag(question = '带薪年假有几天？远程办公有什么规定？') {
    return agent.invoke({ messages: [{ role: 'user', content: question }] }, invokeConfig());
}

if (isMain(import.meta.url)) {
    printResult('RAG Agent', await runRag());
}
