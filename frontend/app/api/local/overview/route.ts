import { NextResponse } from "next/server";
import { loadLocalOverview } from "../../../../lib/localData";

export async function GET() {
  const payload = loadLocalOverview();
  return NextResponse.json(payload);
}
