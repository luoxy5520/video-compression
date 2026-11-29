import requests,pathlib,concurrent.futures,json
from bs4 import BeautifulSoup
D=pathlib.Path(__file__).resolve().parents[1]/'papers';out=[]
urls={
'compressai_train.py':'https://raw.githubusercontent.com/InterDigitalInc/CompressAI/v1.2.8/examples/train.py',
'compressai_entropy.py':'https://raw.githubusercontent.com/InterDigitalInc/CompressAI/v1.2.8/compressai/entropy_models/entropy_models.py',
'dcvc_rt_video.py':'https://raw.githubusercontent.com/microsoft/DCVC/main/DCVC-family/DCVC-RT/src/models/video_model.py',
'dcvc_rt_common.py':'https://raw.githubusercontent.com/microsoft/DCVC/main/DCVC-family/DCVC-RT/src/models/common_model.py',
'dcvc_rt_entropy.py':'https://raw.githubusercontent.com/microsoft/DCVC/main/DCVC-family/DCVC-RT/src/models/entropy_models.py',
'dcvc_rt_test.py':'https://raw.githubusercontent.com/microsoft/DCVC/main/DCVC-family/DCVC-RT/test_video.py',
'dcvc_hem_video.py':'https://raw.githubusercontent.com/microsoft/DCVC/main/DCVC-family/DCVC-HEM/src/models/video_model.py',
'compressai_tutorial.txt':'https://interdigitalinc.github.io/CompressAI/tutorials/tutorial_train.html',
'gnvc_cvpr_supp.pdf':'https://openaccess.thecvf.com/content/CVPR2026/supplemental/Mao_Generative_Neural_Video_CVPR_2026_supplemental.pdf',
'google_vcu.txt':'https://research.google/pubs/warehouse-scale-video-acceleration-co-design-and-deployment-in-the-wild/',
'maxine.txt':'https://docs.nvidia.com/nim/maxine',
'genvc.txt':'https://www.microsoft.com/en-us/research/publication/generative-video-compression-with-adaptive-score-distillation/'}
def get(kv):
 k,u=kv
 try:
  r=requests.get(u,timeout=45);r.raise_for_status()
  if k.endswith('.txt'):(D/k).write_text(BeautifulSoup(r.text,'html.parser').get_text('\n',strip=True))
  else:(D/k).write_bytes(r.content)
  if k.endswith('.pdf'):
   from pypdf import PdfReader
   (D/(k+'.txt')).write_text('\n'.join(f'PAGE {n+1}\n'+p.extract_text() for n,p in enumerate(PdfReader(D/k).pages)))
  return {'file':k,'url':u,'status':r.status_code}
 except Exception as e:return {'file':k,'url':u,'error':str(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:out=list(ex.map(get,urls.items()))
(D.parent/'code_source_manifest.json').write_text(json.dumps(out,indent=2));print(out)
