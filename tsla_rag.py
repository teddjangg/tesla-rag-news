# %%
!pip install langchain langchain-openai langchain-community langchain-text-splitters chromadb beautifulsoup4 requests python-dotenv openai newsapi-python yfinance

# %%
import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import yfinance as yf

from newsapi import NewsApiClient
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()
newsapi = NewsApiClient(api_key=os.getenv('NEWSAPI_KEY'))
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# %%
def get_tesla_news(page_size=20):
    return newsapi.get_everything(
        q='Tesla TSLA',
        language='en',
        sort_by='publishedAt',
        page_size=page_size
    )

def filter_tesla_news(articles):
    must_keywords = ['tesla', 'tsla']
    blocked_domains = ['consent.yahoo.com']
    filtered = []
    for a in articles['articles']:
        title = a['title'].lower()
        url = a['url']
        if any(domain in url for domain in blocked_domains):
            continue
        if any(keyword in title for keyword in must_keywords):
            filtered.append({
                'title': a['title'],
                'url': url,
                'published': a['publishedAt']
            })
    return filtered

def get_article_content(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=5)
        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = soup.find_all('p')
        content = ' '.join([p.get_text(strip=True) for p in paragraphs])
        if len(content) < 200:
            return None
        return content[:3000]
    except:
        return None

def collect_articles():
    raw = get_tesla_news()
    filtered = filter_tesla_news(raw)
    articles_with_content = []
    for n in filtered:
        content = get_article_content(n['url'])
        if content:
            articles_with_content.append({
                'title': n['title'],
                'url': n['url'],
                'published': n['published'],
                'content': content
            })
            print(f"✅ {n['title'][:50]}...")
        else:
            print(f"❌ 실패: {n['title'][:50]}...")
    print(f"\n총 {len(articles_with_content)}개 수집 완료")
    return articles_with_content

# %%
def build_vectorstore(articles_with_content):
    docs = [
        Document(
            page_content=a['content'],
            metadata={
                'title': a['title'],
                'url': a['url'],
                'published': a['published']
            }
        )
        for a in articles_with_content
    ]
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(f"청크 수: {len(chunks)}개")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory="./tesla_db"
    )
    return vectorstore

# %%
def get_tesla_price_change():
    tsla = yf.Ticker("TSLA")
    hist = tsla.history(period="2d")
    if len(hist) < 2:
        return None
    prev_close = hist['Close'].iloc[-2]
    curr_close = hist['Close'].iloc[-1]
    change_pct = ((curr_close - prev_close) / prev_close) * 100
    return {
        'current': round(curr_close, 2),
        'change_pct': round(change_pct, 2)
    }

# %%
def get_final_answer(vectorstore, query_ko="테슬라 하락이나 상승한 이유가 뭐야"):
    price = get_tesla_price_change()
    direction = "상승" if price['change_pct'] > 0 else "하락"

    # 변동폭 경고 메시지
    if abs(price['change_pct']) < 3.0:
        warning = f"⚠️ 변동폭이 작아 ({abs(price['change_pct'])}%) 뉴스 근거가 부족할 수 있습니다.\n"
    else:
        warning = ""

    query_en = f"Tesla stock {direction} reason today news"
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke(query_en)
    context = "\n\n".join([doc.page_content for doc in docs])

    messages = [
        SystemMessage(content="""You are a financial analyst.
Answer based ONLY on the provided news articles.
If insufficient information, say '오늘 유의미한 뉴스를 찾지 못했습니다'.
Always answer in Korean. Be concise, 3-4 sentences max."""),
        HumanMessage(content=f"뉴스:\n{context}\n\n질문: {query_ko}")
    ]

    response = llm.invoke(messages)

    print(f"테슬라 전일 대비 {direction} {abs(price['change_pct'])}% (${price['current']})")
    print(warning)
    print(response.content)
    print()
    print("--- 근거 ---")
    seen = set()
    for doc in docs:
        url = doc.metadata['url']
        if url not in seen:
            print(f"- {doc.metadata['title'][:50]}")
            print(f"  {url}")
            seen.add(url)

# %%
articles_with_content = collect_articles()
vectorstore = build_vectorstore(articles_with_content)
get_final_answer(vectorstore)


# %%
