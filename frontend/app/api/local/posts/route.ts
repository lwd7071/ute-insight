import { NextRequest, NextResponse } from "next/server";
import { loadProcessedRecords } from "../../../../lib/localData";

export async function GET(request: NextRequest) {
  const { searchParams } = new URL(request.url);
  const entity = searchParams.get("entity") ?? "all";
  const split = searchParams.get("split") ?? "all";
  const query = (searchParams.get("q") ?? "").trim().toLowerCase();
  const limit = Math.min(200, Math.max(1, Number(searchParams.get("limit") ?? "50") || 50));

  const all = loadProcessedRecords();
  const filtered = all.filter((r) => {
    if (r.split === "test") return false; // Keep Test rows hidden from explorer/tuning
    if (entity !== "all" && r.entity !== entity) return false;
    if (split !== "all" && r.split !== split) return false;
    if (query && !r.text_clean.toLowerCase().includes(query) && !r.text_basic.toLowerCase().includes(query)) {
      return false;
    }
    return true;
  });

  return NextResponse.json({
    items: filtered.slice(0, limit),
    total: filtered.length,
    source: all.length > 0 ? "local-data" : "empty",
  });
}
