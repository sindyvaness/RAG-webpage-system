import { ChatOllama, OllamaEmbeddings } from "@langchain/ollama";
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import chalk from "chalk";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MemoryVectorStore } from "langchain/vectorstores/memory";
import { ChatPromptTemplate } from "@langchain/core/prompts";

const OLLAMA_URL = "http://localhost:11434";

const chatModel = new ChatOllama({model: "mistral", baseUrl: OLLAMA_URL});

const cheriorLoader = new CheerioWebBaseLoader("https://en.wikipedia.org/wiki/Llama_(language_model)",
    {selector: "p, h1, h2, h3, h4, h5, h6"});

const docs = await cheriorLoader.load();

// Splitting the docs
const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500, chunkOverlap: 100 });

const splittedDocs = await textSplitter.splitDocuments(docs);

// Creating the embeddings
const embeddingModel = new OllamaEmbeddings( {model: "mxbai-embed-large"});

// Storing the embeddings (creating the vector store)
const vectorStore = await MemoryVectorStore.fromDocuments(splittedDocs, embeddingModel);

const retriever = vectorStore.asRetriever({ k: 1});


let q = "What is llama?";

let rgaContext = await retriever.invoke(q);

const promptTemplate = ChatPromptTemplate.fromTemplate(`
    Use the following context to answer the question. 
    If you don't kno the answer just say 'I don't know'
    keep the answer short and concise
    context: {context}, question: {question}`);

const chain = promptTemplate.pipe(chatModel);

// Using the context
console.log(chalk.yellow(q));
let response = await chain.invoke({ context: rgaContext, question: q });
console.log(chalk.green(response.content));

// Not using the context
response = await chatModel.invoke(q);
console.log(chalk.cyan(response.content));
