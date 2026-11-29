"""장기이평선 눌림 반등 레이더 — 신호 수집 (GitHub Actions)

규칙 (2021~2026 S&P 500 코랩 검증, 1·2차 합쳐 2,500여 개 조합 비교 후 선정):
  몇 달 동안 크게 오른 종목이, 상승 중인 장기이평선에 '처음' 내려와 닿은 날 = 신호
  → 다음 거래일 시가 매수, 익절가 도달 / 종가가 이평선 아래 일정 % 이탈 / 최대 보유일 중 먼저 오는 것에 매도

모드
  full  일봉 전체 다시 받아 신호·관심 종목·추적 계산 (장 마감 후, 개장 1시간 전)
  live  관심·보유 종목 현재가만 (프리·장중·애프터, 30분마다)

만드는 파일 (docs/data/)
  data.json  전략별 오늘 신호, 관심 종목, 최근 신호 추적
  live.json  현재가
"""
import io
import json
import os
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(__file__), "..", "docs", "data")
os.makedirs(DATA, exist_ok=True)
ET = ZoneInfo("America/New_York")

# 공통 신호 조건
COMMON = {
    "lb": 84,            # '몇 달 상승' = 최근 4개월(84거래일)
    "above": 0.80,       # 그 기간 종가가 이평선 위에 있던 날 80% 이상
    "touch_up": 0.01,    # 저가가 이평선 +1% 이내 = 닿음
    "break_down": 0.03,  # 종가가 이평선 -3% 밑이면 '붕괴'로 제외
    "away_days": 10,     # 직전 10거래일은
    "away_gap": 0.03,    #   저가가 이평선보다 3% 넘게 위 (처음 내려온 눌림만)
    "slope_days": 20,    # 이평선이 20거래일 전보다 높아야(상승 중)
}

STRATS = [
    {"id": "ma60", "ma": 60, "runup": 0.50, "tp": 0.12, "sl": 0.10, "hold": 40,
     "name": "60일선 눌림",
     "bt": {"trades": 167, "win": 65.3, "avg": 4.07, "excess": 2.97, "pf": 2.04, "days": 12.9,
            "years": "6/6", "h1": 4.50, "h2": 3.71}},
    {"id": "ma224", "ma": 224, "runup": 0.25, "tp": 0.10, "sl": 0.10, "hold": 15,
     "name": "224일선 눌림",
     "bt": {"trades": 87, "win": 69.0, "avg": 4.11, "excess": 2.90, "pf": 3.26, "days": 10.1,
            "years": "5/6", "h1": 4.76, "h2": 3.57}},
]
TRACK_DAYS = 120   # 최근 신호 추적 기간(거래일)
WATCH_GAP = 8.0    # 하루 8% 이내 하락이면 닿는 종목 = 관심 종목

SECTOR_KO = {
    "Information Technology": "정보기술", "Health Care": "헬스케어", "Financials": "금융",
    "Consumer Discretionary": "경기소비재", "Communication Services": "커뮤니케이션",
    "Industrials": "산업재", "Consumer Staples": "필수소비재", "Energy": "에너지",
    "Utilities": "유틸리티", "Real Estate": "부동산", "Materials": "소재",
}


def save(name, obj):
    with open(os.path.join(DATA, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def load(name, default):
    try:
        with open(os.path.join(DATA, name), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def universe():
    """S&P 500 종목 {티커: {n: 회사명, s: 업종}}"""
    import requests
    try:
        html = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                            headers={"User-Agent": "Mozilla/5.0 (ma-pullback)"}, timeout=30).text
        t = pd.read_html(io.StringIO(html))[0]
        t = t.rename(columns={"Security": "Name", "GICS Sector": "Sector"})
    except Exception as e:
        print("위키 실패 → 예비 목록", e)
        t = pd.read_csv("https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
                        storage_options={"User-Agent": "Mozilla/5.0"})
        t = t.rename(columns={"Security": "Name", "GICS Sector": "Sector"})
    out = {}
    for _, r in t.iterrows():
        s = str(r["Symbol"]).replace(".", "-").strip()
        out[s] = {"name": str(r.get("Name", s)), "sec": SECTOR_KO.get(str(r.get("Sector", "")), str(r.get("Sector", "")))}
    if len(out) < 400:
        raise RuntimeError(f"종목 목록 이상: {len(out)}개")
    return out


def download(tickers):
    import yfinance as yf
    parts = {k: [] for k in ["Open", "High", "Low", "Close"]}
    for i in range(0, len(tickers), 100):
        d = yf.download(tickers[i:i + 100], period="2y", auto_adjust=True, progress=False,
                        threads=True, group_by="column")
        for k in parts:
            parts[k].append(d[k])
    data = {k: pd.concat(v, axis=1).sort_index() for k, v in parts.items()}
    # 장중에 받으면 오늘 일봉이 미완성 → 미국장 마감(16:00 ET) 전이면 오늘 줄은 버림
    now = datetime.now(ET)
    last = data["Close"].index[-1]
    if last.date() == now.date() and (now.hour * 60 + now.minute) < 16 * 60 + 15:
        data = {k: v.iloc[:-1] for k, v in data.items()}
        print("장중 미완성 일봉 제외:", last.date())
    return data


def r2(x, n=2):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def compute(data, uni, st):
    C, L, O, H = data["Close"], data["Low"], data["Open"], data["High"]
    m, c = st["ma"], COMMON
    ma = C.rolling(m, min_periods=m).mean()
    lowr, closer = L / ma, C / ma
    touch = (lowr <= 1 + c["touch_up"]) & (closer >= 1 - c["break_down"])
    away = lowr.shift(1).rolling(c["away_days"]).min() > 1 + c["away_gap"]
    slope = ma > ma.shift(c["slope_days"])
    runup = C.rolling(20).max() / C.shift(c["lb"]) - 1
    abv = (C > ma).astype(float).rolling(c["lb"]).mean()
    trend = (runup >= st["runup"]) & (abv >= c["above"]) & slope
    sig = touch & away & trend

    dates = C.index
    T = len(dates)
    info = lambda s: uni.get(s, {"name": s, "sec": ""})  # noqa: E731

    # 1) 최근 신호 추적 (마지막 날 신호 = 내일 시가 매수 대기)
    recent = []
    start = max(0, T - TRACK_DAYS)
    sv = sig.values
    for t in range(start, T):
        for j in np.nonzero(sv[t])[0]:
            s = C.columns[j]
            row = {"s": s, **info(s), "d": dates[t].strftime("%Y-%m-%d"),
                   "ma": r2(ma.iat[t, j]), "c": r2(C.iat[t, j]), "up": r2(runup.iat[t, j] * 100, 1)}
            if t == T - 1:
                row.update(st="대기", note="다음 거래일 시가 매수")
                row["tp_ref"] = r2(C.iat[t, j] * (1 + st["tp"]))   # 종가 기준 참고 익절가
                row["sl_ref"] = r2(ma.iat[t, j] * (1 - st["sl"]))
                recent.append(row)
                continue
            e = O.iat[t + 1, j]
            if not np.isfinite(e) or e <= 0:
                continue
            tp_px = e * (1 + st["tp"])
            status, px, k_exit = "보유", None, None
            for k in range(t + 1, min(T, t + 1 + st["hold"])):
                hit_sl = C.iat[k, j] < ma.iat[k, j] * (1 - st["sl"])
                hit_tp = H.iat[k, j] >= tp_px
                if hit_sl:
                    status, px, k_exit = "손절", C.iat[k, j], k
                    break
                if hit_tp:
                    status, px, k_exit = "익절", max(tp_px, O.iat[k, j]), k
                    break
            held = (k_exit if k_exit is not None else T - 1) - t
            if status == "보유" and held >= st["hold"]:
                k_exit = t + st["hold"]
                status, px, held = "기간만료", C.iat[k_exit, j], st["hold"]
            last_px = px if px is not None else C.iat[T - 1, j]
            row.update(st=status, buy=r2(e), tp=r2(tp_px), sl=r2(ma.iat[T - 1, j] * (1 - st["sl"])) if status == "보유" else None,
                       px=r2(last_px), ret=r2((last_px / e - 1) * 100), days=int(held),
                       left=max(0, st["hold"] - held) if status == "보유" else 0,
                       exit=dates[k_exit].strftime("%Y-%m-%d") if k_exit is not None else None,
                       ma_now=r2(ma.iat[T - 1, j]))
            recent.append(row)
    order = {"대기": 0, "보유": 1}
    recent = sorted(recent, key=lambda r: (order.get(r["st"], 2), -int(r["d"].replace("-", ""))))

    # 2) 관심 종목: 상승 조건 충족 + 최근 10일 내내 이평선 3% 넘게 위(=다음 날 닿으면 '첫 닿음' 신호가 됨)
    #    + 이평선까지 남은 거리 WATCH_GAP% 이내. 하루 이 정도 빠지면 신호가 나는 종목들
    t = T - 1
    fresh_next = lowr.rolling(c["away_days"]).min().iloc[t] > 1 + c["away_gap"]
    watch = []
    for s in C.columns:
        if not bool(trend.iat[t, C.columns.get_loc(s)]) or not bool(fresh_next[s]):
            continue
        tpx = ma.at[dates[t], s] * (1 + c["touch_up"])
        need = (tpx / C.at[dates[t], s] - 1) * 100       # 닿으려면 필요한 하락(저가 기준, 음수)
        if not (np.isfinite(need) and -WATCH_GAP <= need < 0):
            continue
        watch.append({"s": s, **info(s), "c": r2(C.at[dates[t], s]), "ma": r2(ma.at[dates[t], s]),
                      "gap": r2((C.at[dates[t], s] / ma.at[dates[t], s] - 1) * 100),
                      "touch": r2(tpx), "need": r2(need), "up": r2(runup.at[dates[t], s] * 100, 1)})
    watch.sort(key=lambda r: -r["need"])

    closed = [r for r in recent if r["st"] in ("익절", "손절", "기간만료")]
    summ = None
    if closed:
        rr = np.array([r["ret"] for r in closed], float) - 0.2
        summ = {"n": len(closed), "win": r2((rr > 0).mean() * 100, 1), "avg": r2(rr.mean())}
    return {"id": st["id"], "name": st["name"], "ma": m,
            "rule": {"runup": int(st["runup"] * 100), "tp": int(st["tp"] * 100),
                     "sl": int(st["sl"] * 100), "hold": st["hold"]},
            "bt": st["bt"], "recent": recent, "watch": watch, "live_summary": summ}


def live_quotes(symbols, ref=None):
    """ref: 종목별 마지막 종가 — 5분봉 이상치(종가와 15% 넘게 차이)는 버림"""
    ref = ref or {}
    import yfinance as yf
    if not symbols:
        save("live.json", {"t": datetime.now(timezone.utc).isoformat(timespec="minutes"), "q": {}})
        return
    raw = yf.download(sorted(symbols), period="5d", interval="5m", prepost=True,
                      progress=False, threads=True)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(sorted(symbols)[0])
    q = {}
    for s in symbols:
        if s not in raw.columns:
            continue
        col = raw[s].dropna()
        if col.empty:
            continue
        ts = col.index[-1].tz_convert(ET)
        hm = ts.hour * 60 + ts.minute
        sess = "프리마켓" if hm < 570 else "장중" if hm < 960 else "애프터마켓"
        v = float(col.iloc[-1])
        if s in ref and ref[s] and abs(v / ref[s] - 1) > 0.15:
            print("이상 시세 제외", s, v, ref[s])
            continue
        q[s] = [round(v, 2), ts.strftime("%m/%d %H:%M"), sess]
    save("live.json", {"t": datetime.now(timezone.utc).isoformat(timespec="minutes"), "q": q})
    print(f"live: {len(q)}")


def tracked_symbols(d):
    """{종목: 마지막 종가}"""
    out = {}
    for st in d.get("strategies", []):
        out.update({r["s"]: r["c"] for r in st["watch"]})
        out.update({r["s"]: (r.get("px") or r.get("c")) for r in st["recent"] if r["st"] in ("대기", "보유")})
    return out


def full():
    uni = universe()
    data = download(sorted(uni))
    good = [s for s in data["Close"].columns if data["Close"][s].count() > 250]
    data = {k: v[good] for k, v in data.items()}
    out = {"updated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
           "last": data["Close"].index[-1].strftime("%Y-%m-%d"), "n": len(good),
           "common": COMMON, "strategies": [compute(data, uni, st) for st in STRATS]}
    save("data.json", out)
    for st in out["strategies"]:
        print(st["name"], "신호추적", len(st["recent"]), "관심", len(st["watch"]))
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    d = full() if mode == "full" else load("data.json", {})
    try:
        ref = tracked_symbols(d)
        live_quotes(set(ref), ref)
    except Exception as e:
        print("live 실패", e)
