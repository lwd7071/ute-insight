"""Ensure shared frontend local fallback never indexes held-out classification data."""
import shutil
import subprocess
import json
import pytest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def test_local_search_visible_only():
    node=shutil.which("node")
    if not node:
        pytest.skip("Node unavailable")
    version=subprocess.check_output([node,"--version"],text=True)
    if int(version.lstrip("v").split(".")[0])<22:
        pytest.skip("Node 22+ needed for TypeScript strip-types")
    code=r"""import {loadProcessedRecords,searchLocalCorpus,safeProcessedText} from './frontend/lib/localData.ts';
const rows=loadProcessedRecords();
if(rows.some(r=>!['train','validation'].includes(r.split))) throw Error('locked split exposed');
const results=searchLocalCorpus({query:'\u0111\u0103ng k\u00fd h\u1ecdc ph\u1ea7n',mode:'post_and_comment',topK:10,hideSpam:true,preferAnswers:true});
if(results.length!==10 || new Set(results.map(r=>r.post_id)).size!==results.length) throw Error('thread ranking failure');
if(results.some(r=>r.relevance_score<0||r.relevance_score>1)) throw Error('score outside range');
const text=safeProcessedText('user@example.com 0912345678 24123456 @example https://example.com');
if(['user@example.com','0912345678','24123456','@example','https://example.com'].some(x=>text.includes(x))) throw Error('PII exposed');
console.log(JSON.stringify({visible:rows.length,hits:results.length}));
"""
    result=subprocess.check_output([node,"--experimental-strip-types","--input-type=module","-e",code],cwd=ROOT,text=True)
    assert json.loads(result)=={"visible":3583,"hits":10}
