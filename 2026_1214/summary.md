# RAG基本内容

RAG（Retrieval-Augmented Generation，检索增强生成）是一种结合了信息检索技术与语言生成模型的人工智能技术。该技术通过从外部知识库中检索相关信息，并将其作为提示（Prompt）输入给大型语言模型（LLMs），以增强模型处理知识密集型任务的能力，如问答、文本摘要、内容生成等。RAG模型由Facebook AI Research（FAIR）团队于2020年首次提出，并迅速成为大模型应用中的热门方案。RAG是一种 AI 框架，它将传统信息检索系统（例如数据库）的优势与生成式大语言模型 (LLM) 的功能结合在一起。

RAG技术结合了大型语言模型的强大生成能力和检索系统的精确性。它允许模型在生成文本时，从外部知识库中检索相关信息，从而提高生成内容的准确性、相关性和时效性。这种方法不仅增强了模型的回答能力，还减少了生成错误信息的风险。

![image-20261214000017506](C:\Users\华为\AppData\Roaming\Typora\typora-user-images\image-20261214000017506.png)

**大语言模型面临以下几个问题：**

1.知识截止：当 LLM 返回的信息与模型的训练数据相比过时时。每个基础模型都有知识截止，这意味着其知识仅限于训练时可用的数据。

2.幻觉：当模型自信地做出错误反应时，就会发生幻觉。

3.数据安全问题：可能存在敏感信息泄露风险

**RAG优点**：

RAG技术通过检索外部知识库，避免了幻觉问题的困扰。相较于单纯依赖大型语言模型对海量文本数据的学习，RAG允许模型在生成文本时从事实丰富的外部知识库中检索相关信息。

RAG技术的时效性优势使其在处理实效性较强的问题时更为可靠。通过与外部知识库的连接，RAG确保了模型可以获取最新的信息，及时适应当前的事件和知识。

与传统的知识库问答（KBQA）相比，RAG技术在知识检索方面更加灵活，不仅能够从结构化的知识库中检索信息，还能够应对非结构化的自然语言文本。

**RAG的目的**：通过从外部知识库检索相关信息来辅助大语言模型生成更准确、更丰富的文本内容。

**检索：**检索是RAG流程的第一步，从预先建立的知识库中检索与问题相关的信息。这一步的目的是为后续的生成过程提供有用的上下文信息和知识支撑。

**增强：**RAG中增强是将检索到的信息用作生成模型（即大语言模型）的上下文输入，以增强模型对特定问题的理解和回答能力。这一步的目的是将外部知识融入生成过程中，使生成的文本内容更加丰富、准确和符合用户需求。通过增强步骤，LLM模型能够充分利用外部知识库中的信息。

**生成**：RAG流程的最后一步。这一步的目的是结合LLM生成符合用户需求的回答。生成器会利用检索到的信息作为上下文输入，并结合大语言模型来生成文本内容。

## RAG使用流程

1.数据准备与知识库构建：

收集数据：首先，需要收集与问答系统相关的各种数据，这些数据可以来自文档、网页、数据库等多种来源。

数据清洗：对收集到的数据进行清洗，去除噪声、重复项和无关信息，确保数据的质量和准确性。

知识库构建：将清洗后的数据构建成知识库。这通常包括将文本分割成较小的片段（chunks），使用文本嵌入模型（如GLM）将这些片段转换成向量，并将这些向量存储在向量数据库（如FAISS、Milvus等）中。

**2.检索模块设计：**

问题向量化：当用户输入查询问题时，使用相同的文本嵌入模型将问题转换成向量。

相似度检索：在向量数据库中检索与问题向量最相似的知识库片段（chunks）。这通常通过计算向量之间的相似度（如余弦相似度）来实现。

结果排序：根据相似度得分对检索到的结果进行排序，选择最相关的片段作为后续生成的输入。

**3.生成模块设计**

上下文融合：将检索到的相关片段与原始问题合并，形成更丰富的上下文信息。

大语言模型生成：使用大语言模型（如QWEN2）基于上述上下文信息生成回答。大语言模型会学习如何根据检索到的信息来生成准确、有用的回答。

## RAG工作流程

通过检索增强技术，将用户查询与索引知识融合，利用大语言模型生成准确回答。

![image-20261214002452105](C:\Users\华为\AppData\Roaming\Typora\typora-user-images\image-20261214002452105.png)



# 基于 langchain 搭建一个完整的 RAG 系统

1.文档加载器：从 PDF、Word、网页等不同来源读取文档，统一成 Document 对象。

2.文档转换器：清洗、切分、过滤，把长文档变成适合检索的 chunk。

3.文本嵌入模型：把非结构化文本变成浮点向量。

4.向量存储：保存并检索 embedding 数据。

5.检索器：按问题查询向量库，返回相关片段；还可以包装成工具交给 Agent 调用。

## 文档加载

我们可以使用 LangChain 的 PyMuPDFLoader 来读取知识库的 PDF 文件。PyMuPDFLoader 是 PDF 解析器中速度最快的一种，结果会包含 PDF 及其页面的详细元数据，并且每页返回一个文档。

```python
from langchain_community.document_loaders import PyMuPDFLoader
filepath="........."

doc_loader = UnstructuredWordDocumentLoader(file_path=filepath,mode="elements")

documents = doc_loader.load()

print(type(documents))  #list

print(len(documents))

print(type(documents[0]))  #Document
print(documents[0])
```

## 数据清洗

我们期望知识库的数据尽量是有序的、优质的、精简的，因此我们要删除低质量的、甚至影响理解的文本数据。我们可以使用正则匹配来去掉HTML、URL、邮箱、电话、异常字符等，同时还需要处理记载进来的文档中的一些大的异常的换行符号。

```python
from langchain_community.document_loaders import PyMuPDFLoader
import re

# 1. 加载文档
loader = PyMuPDFLoader(r"...")
documents = loader.load()

# 2. 清洗文本（在分割前）
def clean_pdf_text(text: str) -> str:
    _SECTION_HEADERS = "提示信息|警告！|注意！|说明！|帮助信息|图标和插图说明"
    """清洗 PDF 提取文本中的排版折行，保留段落/标题结构。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 合并汉字之间的排版折行（如 造\n成、版\n本）
    text = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", text)

    # 合并标点后的折行（如 部位，\n其他）
    text = re.sub(r"(?<=[，。；：！？、）」』])\n(?=[\u4e00-\u9fff])", "", text)

    # 在常见标题词后恢复换行，避免「提示信息警告！」粘在一起
    text = re.sub(rf"({_SECTION_HEADERS})(?=[\u4e00-\u9fff])", r"\1\n", text)

    # 多个空行压成段落分隔
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

# 对每个文档应用清洗
from langchain_core.documents import Document

cleaned_documents = []
for doc in documents:
    cleaned_content = clean_pdf_text(doc.page_content)
    cleaned_doc = Document(
        page_content=cleaned_content,
        metadata=doc.metadata
    )
    cleaned_documents.append(cleaned_doc)
print(cleaned_documents[0])
```

## 文本分割

由于单个文档的长度往往会超过模型支持的上下文，导致检索得到的知识太长超出模型的处理能力，因此，在构建向量知识库的过程中，我们往往需要对文档进行分割，将单个文档按长度或者按固定的规则分割成若干个 chunk，然后将每个 chunk 转化为词向量，存储到向量数据库中。在检索时，我们会以 chunk 作为检索的元单位，也就是每一次检索到 k 个 chunk 作为模型可以参考来回答用户问题的知识，这个 k 是我们可以自由设定的。

**缺陷：**

1.分割粒度太大可能导致检索不精准，粒度太小可能导致信息不全面

2.问题的答案可能跨越两个片段

![image-20261214004319373](C:\Users\华为\AppData\Roaming\Typora\typora-user-images\image-20261214004319373.png)

## 过滤

过滤发生在加载之后、入库之前，目的有两个：把明显无用的内容挡在向量库外面，以及避免过短的碎片占据检索名额。

```python
# 切块（中文可用递归分块 + 按句边界）
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader

# 加载文档
loader = PyMuPDFLoader(r"C:/Users/guaizi/Desktop/教学文档/大模型教学文档/large_model/bigmodel/data/car_info.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", " "],
    length_function=len
)
chunks = splitter.split_documents(docs)

# 块级过滤 过滤掉过短的块
chunks = [c for c in chunks if len(c.page_content.strip()) > 30]
```

## 文本词嵌入

词嵌入是词语的一种数值化表现方式，一般情况下会将一个词映射到高纬度 向量中

```python
from langchain_ollama import OllamaEmbeddings
embedding_model = OllamaEmbeddings(model="qwen3-embedding:0.6b")

# #测试词嵌入模型
text = "这是一个测试文本。"
embedding = embedding_model.embed_query(text)
print(f"Embedding: {embedding}")


embeddings = embedding_model.embed_documents([
    "hello world",
    "你好，世界",
    "LangChain: 一个让你的LLM变得更强大的开源框架。",
    "LangChain 就是一个 LLM 编程框架，你想开发一个基于 LLM 应用，需要什么组件它都有，直接使用就行；甚至针对常规的应用流程，它利用链(LangChain中Chain的由来)这个概念已经内置标准化方案了。下面我们从新兴的大语言模型（LLM）技术栈的角度来看看为何它的理念这么受欢迎。",
])
print(f"embeddings: {embeddings}")
print(f"embedding的长度: {len(embeddings)}")
```

## milvus 向量数据库

powershell中启动命令

```
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/milvus-io/milvus/master/scripts/standalone_embed.bat" -OutFile standalone.bat
.\standalone.bat start
```

attu：

```
docker run -d --name attu -p 3000:3000 -e MILVUS_URL=host.docker.internal:19530 zilliz/attu:v2.5
docker start attu
```

Milvus 是一个用于存储 Embeddings 并结合结构化元数据进行检索的向量数据库。可以在 RAG、语义搜索和 Agents 记忆等应用中将其用作检索层：应用程序提供数据、Embeddings 模型和访问规则，而 Milvus 负责存储、索引和检索匹配的实体。

```python
from langchain_milvus import Milvus
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
import asyncio

# 1. 加载文档
loader = PyMuPDFLoader(r"....pdf")
docs = loader.load()

# 2. 分割文档
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=70,
    separators=["\n\n", "\n", "。", "！", "？", " ", ""]
)
split_docs = text_splitter.split_documents(docs[0:10])

# 3. 创建嵌入模型
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b",base_url="http://192.168.1.105:11434")

# 4. 连接到 Milvus 并创建向量存储
vector= Milvus.from_documents(
    documents=split_docs,
    embedding=embeddings,
    connection_args={       # Milvus 端口（默认 19530）
        "uri": "http://192.168.2.147:19530"
    },
    collection_name="car_info_collection"  # 集合名称
)
```

## 多路召回

多路召回是一种在检索或推荐系统的召回阶段，并行使用多种不同策略或模型来获取候选集的技术。其核心目的不是追求单路的精准，而是互补覆盖——确保相关结果尽可能不被遗漏，为后续排序阶段提供更全面的候选池，单一召回方式往往存在盲区。例如，纯语义向量检索擅长理解同义改写，但容易把订单号、型号、专有名词等标识符当作噪声平滑掉；而关键词检索（如 BM25）对精确词项敏感，却无法处理语义泛化。多路召回让不同“专长”的通道并行工作，任一路命中即可进入候选集，从而降低漏召回风险。

**目的是扩充候选集**

**指针对同一个用户问题，从多种检索路径并行召回候选文档，再进行融合、去重与重排序。**

```
├── 基于检索器的多路召回
│   ├── 稠密检索（Dense / Vector Retrieval）  #向量检索
│   ├── 稀疏检索（Sparse / BM25 / Keyword Retrieval）  #关键词检索
│   └── 不同嵌入模型或不同索引的组合(混合检索（Hybrid Retrieval）)
├── 基于查询变换的多路召回
│   ├── 查询扩展（Query Expansion）
│   ├── 查询重写（Query Rewriting）
│   ├── 多查询生成（Multi-Query Generation）
│   └── 查询分解（Query Decomposition，可选）
└── 基于数据源的多路召回
    ├── 不同知识库的检索
    ├── 不同领域文档的检索
    ├── 不同时间分片数据的并行检索
    └── 不同数据模态/结构的检索
```

### BM25

是信息检索中最经典的关键词打分函数之一，属于概率检索模型家族，常被用作多路召回中的"词项检索"通道。它回答的问题是：给定一个查询，一篇文档有多相关？

BM25 在 TF-IDF 的基础上做了两个关键修正，使其更符合实际检索直觉：

1.**词频饱和：**一个词在文档中出现 10 次并不比出现 5 次相关 2 倍。TF 的贡献会逐渐饱和，避免长文档或重复堆砌关键词的文档被过度加权。

2.**文档长度归一化**：长文档天然更容易包含查询词，BM25 对文档长度做惩罚，使长短文档之间可比。

![image-20261214005808138](C:\Users\华为\AppData\Roaming\Typora\typora-user-images\image-20261214005808138.png)

![image-20261214005816206](C:\Users\华为\AppData\Roaming\Typora\typora-user-images\image-20261214005816206.png)