import { NextRequest, NextResponse } from "next/server";
import { loadRunErrors } from "../../../../lib/localData";

export async function GET(request: NextRequest) {
  const { searchParams } = new URL(request.url);
  const modelId = searchParams.get("model") ?? "";
  const taskId = searchParams.get("task") ?? "";
  const runId = searchParams.get("run_id") ?? "";
  const limit = Math.min(50, Math.max(1, Number(searchParams.get("limit") ?? "15") || 15));

  const errors = loadRunErrors(modelId, taskId, runId, limit);
  return NextResponse.json({
    model_id: modelId,
    task_id: taskId,
    run_id: runId,
    total_shown: errors.length,
    errors,
    source: "local-data",
  });
}
