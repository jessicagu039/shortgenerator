from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
import os

app = FastAPI(title="AI Content Planner API", version="0.1.0")

API_KEY = os.getenv("PLANNER_API_KEY", "")

def require_key(x_api_key: Optional[str]):
    if not API_KEY:
        return
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

class VideoRow(BaseModel):
    date: str
    theme_manual: str
    views_24h: Optional[int] = 0
    avg_pct_viewed: Optional[float] = 0.0  # 0..100
    comments: Optional[int] = 0
    subs_gained: Optional[int] = 0

class RankTopicsRequest(BaseModel):
    goal: str = "retention"  # retention | subs | engagement
    rows: List[VideoRow]
    max_topics: int = 5

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/rank_topics")
def rank_topics(payload: RankTopicsRequest, x_api_key: Optional[str] = Header(default=None)):
    require_key(x_api_key)

    df = pd.DataFrame([r.model_dump() for r in payload.rows])
    if df.empty:
        return {"recommendations": []}

    df["views_24h"] = df["views_24h"].fillna(0).clip(lower=0)
    df["comments"] = df["comments"].fillna(0).clip(lower=0)
    df["subs_gained"] = df["subs_gained"].fillna(0)
    df["avg_pct_viewed"] = df["avg_pct_viewed"].fillna(0.0)

    df["comments_per_1k"] = np.where(df["views_24h"] > 0, df["comments"] * 1000 / df["views_24h"], 0)
    df["subs_per_1k"] = np.where(df["views_24h"] > 0, df["subs_gained"] * 1000 / df["views_24h"], 0)

    g = df.groupby("theme_manual", dropna=False).agg(
        avg_ret=("avg_pct_viewed", "mean"),
        avg_comments=("comments_per_1k", "mean"),
        avg_subs=("subs_per_1k", "mean"),
        n=("theme_manual", "count"),
    ).reset_index()

    if payload.goal == "subs":
        g["score"] = 0.4 * g["avg_ret"] + 1.2 * g["avg_subs"] + 0.3 * g["avg_comments"]
    elif payload.goal == "engagement":
        g["score"] = 0.4 * g["avg_ret"] + 1.0 * g["avg_comments"] + 0.4 * g["avg_subs"]
    else:
        g["score"] = 1.0 * g["avg_ret"] + 0.6 * g["avg_comments"] + 0.2 * g["avg_subs"]

    g = g.sort_values("score", ascending=False).head(payload.max_topics)

    recs = []
    for _, row in g.iterrows():
        recs.append({
            "topic": row["theme_manual"],
            "score": float(row["score"]),
            "explain": {
                "avg_pct_viewed": float(row["avg_ret"]),
                "comments_per_1k": float(row["avg_comments"]),
                "subs_per_1k": float(row["avg_subs"]),
                "samples": int(row["n"]),
            }
        })

    return {"recommendations": recs}
