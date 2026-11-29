import concurrent.futures, pathlib, json, hashlib, datetime
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
ROOT=pathlib.Path(__file__).resolve().parents[1]; D=ROOT/'papers';D.mkdir(exist_ok=True)
ids=['2512.05016','2510.09987','2502.20762','2207.05894','2505.16177','2411.19108','2410.19355','2310.01258','2312.10716','2608.04891','2611.13620','2605.22015','2607.15846','2605.25798','2611.08099','2503.20314','2212.09748','1802.01436','1809.02736','2112.09526','2109.15047','2403.06746','2203.10886','2609.00065']
def fetch(i):
 rec={'id':i,'access_date':'2026-11-29','errors':[]}
 for kind,url in [('abs',f'https://arxiv.org/abs/{i}'),('html',f'https://arxiv.org/html/{i}')]:
  try:
   r=requests.get(url,timeout=50);r.raise_for_status();s=BeautifulSoup(r.text,'html.parser');(D/f'{i}_{kind}.txt').write_text(s.get_text('\n',strip=True));
   if kind=='abs':
    rec.update(title=(s.select_one('h1.title').get_text(' ',strip=True).replace('Title:','').strip()),authors=(s.select_one('.authors').get_text(' ',strip=True).replace('Authors:','').strip()),url=url)
   rec[kind]='ok'
  except Exception as e:rec['errors'].append(str(e))
 if i=='2510.09987':
  try:
   r=requests.get(f'https://arxiv.org/pdf/{i}',timeout=90);r.raise_for_status();p=D/f'{i}.pdf';p.write_bytes(r.content);reader=PdfReader(p);(D/f'{i}_fulltext.txt').write_text('\n'.join(f'\nPAGE {n+1}\n'+page.extract_text() for n,page in enumerate(reader.pages)));rec['pdf_pages']=len(reader.pages)
  except Exception as e:rec['errors'].append(str(e))
 return rec
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex: results=list(ex.map(fetch,ids))
(ROOT/'source_manifest.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
print([(r['id'],r.get('title'),r.get('html'),r.get('pdf_pages')) for r in results])
