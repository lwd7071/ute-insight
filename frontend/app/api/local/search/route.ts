import { NextRequest, NextResponse } from "next/server";
import { searchLocalCorpus } from "../../../../lib/localData";

export async function POST(request: NextRequest) {
  try {
    const body = (await request.json()) as {
      query?: string;
      mode?: "post_and_comment" | "post_only" | "comment_only";
      top_k?: number;
      label_source?: "gold" | "predicted";
      filters?: { hide_spam?: boolean; prefer_answers?: boolean };
    };
    if (body.label_source === "predicted") {
      return NextResponse.json({error:"Predicted labels require FastAPI"}, {status:503});
    }
    const query = (body.query ?? "").trim();
    if (!query) {
      return NextResponse.json({ query: "", results: [], total: 0 });
    }
    const mode = body.mode ?? "post_and_comment";
    const topK = Math.min(20, Math.max(1, Number(body.top_k ?? 5) || 5));
    const results = searchLocalCorpus({
      query,
      mode,
      topK,
      hideSpam: body.filters?.hide_spam ?? true,
      preferAnswers: body.filters?.prefer_answers ?? true,
    });
    return NextResponse.json({ query, results, total: results.length, source: "local-data" });
  } catch {
    return NextResponse.json({ error: "Invalid request payload" }, { status: 400 });
  }
}
