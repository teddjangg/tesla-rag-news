# tesla-rag-news

테슬라 장기 투자자를 위한 뉴스 기반 주가 등락 분석 도구

## 왜 만들었나

테슬라 장기 투자자라면 주식이 오르고 내릴 때마다 매도/매수를 고민하는 게 아니라, **"오늘 왜 움직였지?"** 가 더 궁금할 때가 많다.

그 궁금증을 해결하기 위해 만든 도구다. 최신 뉴스를 자동으로 수집하고, RAG(Retrieval-Augmented Generation) 방식으로 오늘 주가 등락과 연관된 뉴스를 찾아 한국어로 요약해준다.

## 어떻게 동작하나

```
뉴스 수집 (NewsAPI)
    ↓
Tesla/TSLA 관련 기사 필터링
    ↓
본문 스크래핑 (BeautifulSoup)
    ↓
청킹 + 벡터 임베딩 (LangChain + ChromaDB)
    ↓
전일 대비 주가 변동 조회 (yfinance)
    ↓
관련 뉴스 검색 (RAG)
    ↓
한국어 분석 답변 (GPT-4o-mini)
```

## 설치 및 실행

```bash
pip install langchain langchain-openai langchain-community langchain-text-splitters chromadb beautifulsoup4 requests python-dotenv openai newsapi-python yfinance
```

`.env` 파일 생성:

```
OPENAI_API_KEY=your_openai_api_key
NEWSAPI_KEY=your_newsapi_key
```

실행:

```bash
jupyter notebook tesla_rag.ipynb
# 또는
python tesla_rag.py
```

## 출력 예시

```
테슬라 전일 대비 하락 3.2% ($245.10)

오늘 테슬라 주가 하락은 주로 FSD 관련 규제 우려와 ...
(3-4문장 한국어 요약)

--- 근거 ---
- Tesla faces new scrutiny over Full Self-Driving...
  https://...
```

## 사용 기술

- **LangChain** — RAG 파이프라인, 벡터 검색, LLM 연동
- **ChromaDB** — 뉴스 청크 벡터 저장소
- **OpenAI** — 임베딩(`text-embedding-3-small`) + 답변 생성(`gpt-4o-mini`)
- **NewsAPI** — 실시간 영어 뉴스 수집
- **yfinance** — 전일 대비 주가 변동 조회
- **BeautifulSoup** — 기사 본문 스크래핑

## 주의사항

- 변동폭이 3% 미만일 경우 뉴스 근거가 부족할 수 있다는 경고가 표시됨
- 뉴스와 주가 변동의 인과관계를 보장하지 않음 — 참고용으로만 활용
- NewsAPI 무료 플랜 기준 최대 20개 기사 수집
