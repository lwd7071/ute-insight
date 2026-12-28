import { NextRequest, NextResponse } from "next/server";
import { findNearestNeighbors } from "../../../../lib/localData";

export async function GET(request: NextRequest) {
  const { searchParams } = new URL(request.url);
  const query = searchParams.get("q") ?? "";
  const entity = searchParams.get("entity") === "comment" ? "comment" : "post";
  const k = Number(searchParams.get("k") ?? "5") || 5;
  const result = findNearestNeighbors({ query, entity, k });
  return NextResponse.json({ ...result, entity, k, source: "local-data" });
}
