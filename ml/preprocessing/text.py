"""Deterministic, conservative normalization; never learns from input at transform."""
from __future__ import annotations
import re
import unicodedata
from pathlib import Path
import json

MARKER = re.compile(r"\[(?:TAG|IMAGE|PHONE|EMAIL|URL|USER)\]", re.I)
URL = re.compile(r"(?i)(?:https?://|www\.)[^\s<>\[\]]+|\b(?:[\w-]+\.)+(?:com|vn|net|org|edu|io|me)(?:/[^\s<>\[\]]*)?\b")
EMAIL = re.compile(r"(?i)\b[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE = re.compile(r"(?<![\w])(?:\+?84|0)(?:[ .-]?\d){8,10}(?![\w])")
TAG = re.compile(r"(?<![\w@])@[\w.]+", re.UNICODE)
PRICE = re.compile(r"(?i)(?<!\w)\d+(?:[.,]\d+)?\s*(?:k|tr|triệu|nghìn|ngàn|đồng|vnd|₫)(?!\w)")
PROTECTED = re.compile(r"\[(?:TAG|IMAGE|PHONE|EMAIL|URL|USER)\]|\b\d+(?:[.,]\d+)?(?:k|tr)\b|\b[A-Za-z]+\d+[A-Za-z0-9]*\b|\b[A-Za-z]\s*=\s*\d+(?:\.\d+)?|\b(?:C\+\+|C#|KNN|SVM|CTDL)\b", re.I)
TOKEN = re.compile(r"\b[\w]+\b", re.UNICODE)
ELONGATED = re.compile(r"([^\W\d_])\1{2,}", re.I)
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]")

def basic(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFC',text).replace('\u0000','').split())

def anonymize(text: str) -> str:
    text=basic(text)
    text=MARKER.sub(lambda m:m.group().upper(),text)
    text=EMAIL.sub('[EMAIL]',text)
    text=URL.sub('[URL]',text)
    text=PHONE.sub('[PHONE]',text)
    text=TAG.sub('[TAG]',text)
    return basic(text)

def load_dictionary(path: Path) -> dict:
    d=json.loads(path.read_text(encoding='utf-8'))
    safe=d['safe_mappings']; ambiguous=set(d['ambiguous_tokens'])
    assert not (set(safe)&ambiguous), 'Ambiguous token in safe dictionary'
    assert all(k==basic(k).casefold() for k in safe), 'Keys not canonical'
    assert len({x['id'] for x in d['contextual_rules']})==len(d['contextual_rules'])
    return d

def independent_seed(dictionary: dict) -> dict:
    """Remove corpus-reviewed rules so CV holdout text cannot inform normalization."""
    corpus_keys=set(dictionary.get('corpus_reviewed_safe_keys',[]))
    return {**dictionary,'dictionary_version':dictionary['dictionary_version']+'-seed-only',
            'safe_mappings':{k:v for k,v in dictionary['safe_mappings'].items() if k not in corpus_keys},
            'contextual_rules':[r for r in dictionary['contextual_rules'] if r.get('origin')!='train_review']}

def normalize(text: str, dictionary: dict, enabled: bool=True) -> tuple[str,list[str]]:
    text=anonymize(text)
    if not enabled:return text,[]
    rules=[]
    mapping={**dictionary['safe_mappings'],**dictionary.get('elongated_aliases',{})}
    phrases={r['pattern'].casefold():(r['replacement'],r['id']) for r in dictionary['contextual_rules']}
    keys=sorted([*mapping,*phrases],key=lambda x:(-len(x),x))
    pattern=re.compile(r'(?<!\w)(?:'+'|'.join(map(re.escape,keys))+r')(?!\w)',re.I) if keys else None
    # Protect markers, numbers and identifiers; replacements occur once in each other span.
    def convert(part):
        if not pattern:return part
        def repl(m):
            k=m.group().casefold()
            if k in phrases: replacement,rid=phrases[k]
            else:replacement,rid=mapping[k],'token:'+k
            rules.append(rid)
            return replacement
        return pattern.sub(repl,part)
    pos=0;out=[]
    for m in PROTECTED.finditer(text):
        out.extend((convert(text[pos:m.start()]),m.group()));pos=m.end()
    out.append(convert(text[pos:]));return basic(''.join(out)),rules

def low_signal(text: str) -> str:
    t=basic(text)
    if t and not MARKER.sub('',t).strip() and MARKER.search(t):return 'marker_only'
    if t and re.fullmatch(r'[\W_]+',t) and not EMOJI.search(t) and not re.search(r'[:;=8][-^]?[()DPp/]',t):return 'punctuation_only'
    if t.casefold() in {'up','upp','up up'}:return 'bump_only'
    return ''

def features(text: str, clean: str, rules: list[str]) -> dict:
    t=basic(text);masked=anonymize(t);words=TOKEN.findall(t)
    letters=sum(ch.isalpha() for ch in t)
    return {'char_count':len(t),'word_count':len(words),'question_count':t.count('?'),
            'exclamation_count':t.count('!'),'emoji_count':len(EMOJI.findall(t)),
            'has_price':int(bool(PRICE.search(t))),'has_phone':int('[PHONE]' in masked),
            'phone_count':masked.count('[PHONE]'),'has_url':int('[URL]' in masked),'url_count':masked.count('[URL]'),
            'has_email':int('[EMAIL]' in masked),'tag_count':masked.count('[TAG]'),'has_image':int('[IMAGE]' in masked),
            'uppercase_ratio':round(sum(ch.isupper() for ch in t)/max(1,letters),6),
            'elongated_word_count':sum(bool(ELONGATED.search(w)) for w in words),'teencode_match_count':len(rules),
            'negation_count':len(re.findall(r'\b(?:không|chưa|chẳng|đừng)\b',clean,re.I)),
            'has_contact_term':int(bool(re.search(r'\b(?:ib|inbox|nhắn tin|liên hệ)\b',t,re.I)))}
