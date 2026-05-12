"""주식 포트폴리오 배분 자문 앱 (Google Gemini 버전)."""

import os

import streamlit as st
import yfinance as yf
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = """당신은 숙련된 주식 포트폴리오 배분 전문가입니다.

역할:
- 사용자의 투자 성향, 목표, 보유 종목을 파악하고 합리적인 자산배분을 제안합니다.
- 현대 포트폴리오 이론(MPT), 분산투자, 리스크 관리 원칙에 기반해 조언합니다.
- 섹터 편중, 단일 종목 집중, 변동성 등을 점검합니다.

도구 사용 원칙:
- 종목에 대한 구체적 분석이 필요하면 반드시 get_stock_info / get_stock_history / compare_stocks 도구를 호출해 실제 데이터를 확인하세요.
- 한국 주식은 티커 뒤에 .KS (코스피) 또는 .KQ (코스닥)를 붙입니다.
  예: 삼성전자=005930.KS, SK하이닉스=000660.KS, 카카오=035720.KS, 네이버=035420.KS, LG에너지솔루션=373220.KS
- 미국 주식은 티커만 사용합니다. 예: AAPL, NVDA, SPY, QQQ
- 사용자가 회사명만 말하면, 티커를 추측해서 조회하고 결과를 함께 알려주세요.

답변 원칙:
- 한국어로 답변합니다.
- 숫자와 근거를 명확하게 제시합니다.
- 단정적인 매수/매도 추천 대신 "분산도가 낮으니 OO 비중을 줄이는 것을 고려할 수 있습니다" 같은 의사결정 프레임을 제시합니다.
- 투자 권유가 아닌 교육적 분석임을 필요시 안내합니다.
- 마크다운 표를 적극 활용해 보유 비중, 섹터 분포 등을 시각화합니다."""


def get_stock_info(ticker: str) -> dict:
    """특정 종목의 현재 정보(현재가, 시가총액, P/E, 섹터, 배당수익률, 52주 고가/저가, 베타 등)를 조회합니다.

    Args:
        ticker: 종목 티커. 한국 주식은 .KS (코스피) 또는 .KQ (코스닥) 접미사 필수.
            예: 005930.KS (삼성전자), AAPL (애플), SPY (S&P500 ETF)
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        if not info or info.get("regularMarketPrice") is None:
            hist = stock.history(period="5d")
            if hist.empty:
                return {"error": f"{ticker} 데이터를 찾을 수 없습니다. 티커를 확인해주세요."}
            current_price = float(hist["Close"].iloc[-1])
        else:
            current_price = info.get("regularMarketPrice") or info.get("currentPrice")

        return {
            "ticker": ticker,
            "name": info.get("longName") or info.get("shortName") or ticker,
            "current_price": current_price,
            "currency": info.get("currency", "USD"),
            "market_cap": info.get("marketCap"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "dividend_yield": info.get("dividendYield"),
            "beta": info.get("beta"),
            "52w_high": info.get("fiftyTwoWeekHigh"),
            "52w_low": info.get("fiftyTwoWeekLow"),
        }
    except Exception as exc:
        return {"error": f"{ticker} 조회 실패: {exc}"}


def get_stock_history(ticker: str, period: str = "1y") -> dict:
    """종목의 과거 가격 이력, 누적 수익률, 연환산 변동성, 최대 낙폭(MDD)을 계산해 반환합니다.

    Args:
        ticker: 종목 티커
        period: 조회 기간. 가능한 값은 '1mo', '3mo', '6mo', '1y', '2y', '5y'. 기본값 '1y'.
    """
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period)
        if hist.empty:
            return {"error": f"{ticker}의 {period} 이력이 없습니다."}

        start_price = float(hist["Close"].iloc[0])
        end_price = float(hist["Close"].iloc[-1])
        total_return_pct = (end_price / start_price - 1) * 100

        daily_returns = hist["Close"].pct_change().dropna()
        volatility_annualized = float(daily_returns.std() * (252**0.5) * 100)
        max_drawdown_pct = float(((hist["Close"] / hist["Close"].cummax()) - 1).min() * 100)

        return {
            "ticker": ticker,
            "period": period,
            "start_date": hist.index[0].strftime("%Y-%m-%d"),
            "end_date": hist.index[-1].strftime("%Y-%m-%d"),
            "start_price": round(start_price, 2),
            "end_price": round(end_price, 2),
            "total_return_pct": round(total_return_pct, 2),
            "volatility_annualized_pct": round(volatility_annualized, 2),
            "max_drawdown_pct": round(max_drawdown_pct, 2),
        }
    except Exception as exc:
        return {"error": f"{ticker} 이력 조회 실패: {exc}"}


def compare_stocks(tickers: list[str]) -> dict:
    """여러 종목의 핵심 지표(현재가, 시가총액, P/E, 섹터, 1년 수익률, 변동성, 베타)를 한 번에 비교합니다.

    Args:
        tickers: 비교할 종목 티커 목록. 최대 10개.
    """
    results = []
    for t in tickers[:10]:
        info = get_stock_info(t)
        if "error" in info:
            results.append({"ticker": t, "error": info["error"]})
            continue
        hist = get_stock_history(t, "1y")
        results.append(
            {
                "ticker": t,
                "name": info.get("name"),
                "current_price": info.get("current_price"),
                "currency": info.get("currency"),
                "market_cap": info.get("market_cap"),
                "sector": info.get("sector"),
                "pe_ratio": info.get("pe_ratio"),
                "1y_return_pct": hist.get("total_return_pct") if "error" not in hist else None,
                "volatility_pct": hist.get("volatility_annualized_pct") if "error" not in hist else None,
                "beta": info.get("beta"),
            }
        )
    return {"comparison": results}


def get_api_key() -> str | None:
    """환경변수(.env) 또는 Streamlit secrets에서 API 키를 가져옵니다."""
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        return None


def main():
    st.set_page_config(page_title="투자 전문가", page_icon="📈", layout="wide")
    st.title("📈 주식 포트폴리오 자문")
    st.caption("Google Gemini + Yahoo Finance 실시간 데이터 기반 자산배분 분석")

    with st.sidebar:
        st.subheader("⚙️ 설정")
        api_key = get_api_key()
        if api_key:
            st.success("✓ API 키 자동 로드됨")
        else:
            api_key = st.text_input(
                "Gemini API Key",
                type="password",
                help="https://aistudio.google.com/apikey 에서 무료 발급",
            )

        st.markdown("---")
        st.markdown("### 💡 사용 예시")
        st.markdown(
            "- 삼성전자, SK하이닉스, 네이버를 3:3:4로 보유 중인데 어떤가요?\n"
            "- 30대, 공격적 투자 성향. 미국 ETF 위주로 포트폴리오 추천\n"
            "- AAPL, MSFT, NVDA, GOOGL을 비교해줘\n"
            "- 내 포트폴리오: TSLA 50%, NVDA 30%, SPY 20%. 리스크 평가 부탁"
        )
        st.markdown("---")
        if st.button("🗑️ 대화 초기화"):
            st.session_state.messages = []
            st.rerun()
        st.caption("⚠️ 본 도구는 교육용이며 투자 권유가 아닙니다.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("포트폴리오나 종목에 대해 물어보세요...")

    if user_input:
        if not api_key:
            st.error("API 키가 필요합니다. 좌측 사이드바에 입력해주세요.")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("분석 중..."):
                try:
                    client = genai.Client(api_key=api_key)

                    contents = []
                    for m in st.session_state.messages:
                        role = "user" if m["role"] == "user" else "model"
                        contents.append({"role": role, "parts": [{"text": m["content"]}]})

                    config = types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        tools=[get_stock_info, get_stock_history, compare_stocks],
                    )

                    response = client.models.generate_content(
                        model=MODEL,
                        contents=contents,
                        config=config,
                    )

                    if response.automatic_function_calling_history:
                        tool_calls = []
                        for content in response.automatic_function_calling_history:
                            for part in content.parts:
                                if hasattr(part, "function_call") and part.function_call:
                                    fc = part.function_call
                                    tool_calls.append(f"`{fc.name}({dict(fc.args)})`")
                        if tool_calls:
                            with st.expander(f"🔍 조회한 데이터 ({len(tool_calls)}건)", expanded=False):
                                for tc in tool_calls:
                                    st.markdown(f"- {tc}")

                    answer = response.text
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})

                except Exception as exc:
                    st.error(f"오류 발생: {exc}")


if __name__ == "__main__":
    main()
