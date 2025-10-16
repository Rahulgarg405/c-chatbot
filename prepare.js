import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { PineconeStore } from "@langchain/pinecone";
import { Pinecone as PineconeClient } from "@pinecone-database/pinecone";

// Custom E5 embeddings class calling Pinecone inference API
class E5Embeddings {
  constructor() {
    this.modelName = "multilingual-e5-large";
  }
  async embedDocuments(documents) {
    const pinecone = new PineconeClient();

    const response = await pinecone.inference.embed(this.modelName, documents, {
      inputType: "passage",
      truncate: "END",
    });
    return response.data.map((item) => item.values);
  }
  async embedQuery(query) {
    return (await this.embedDocuments([query]))[0];
  }
}

const embeddings = new E5Embeddings();

const pinecone = new PineconeClient();

const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

export const vectorStore = await PineconeStore.fromExistingIndex(embeddings, {
  pineconeIndex,
  maxConcurrency: 5,
});

export async function indexTheDocument(filePath) {
  const loader = new PDFLoader(filePath, { splitPages: false });
  const doc = await loader.load();

  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 500,
    chunkOverlap: 100,
  });

  const texts = await textSplitter.splitText(doc[0].pageContent);

  const documents = texts.map((chunk) => ({
    pageContent: chunk,
    metadata: doc[0].metadata,
  }));

  await vectorStore.addDocuments(documents);
}
