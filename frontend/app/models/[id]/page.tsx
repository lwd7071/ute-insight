import { ModelRunDetail } from "../../../components/ModelRunDetail";

export const dynamic = "force-dynamic";

export default async function ModelDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <ModelRunDetail id={id} />;
}
