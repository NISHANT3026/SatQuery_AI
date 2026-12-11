import io,json,sys,threading,unittest,urllib.request,urllib.error,urllib.parse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from http.server import ThreadingHTTPServer
import app
from src.samples import sample_cases
from src.data import read_jsonl

class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),app.Handler)
        threading.Thread(target=cls.server.serve_forever,daemon=True).start();cls.base=f"http://127.0.0.1:{cls.server.server_port}"
    @classmethod
    def tearDownClass(cls):cls.server.shutdown();cls.server.server_close()
    def request(self,url,data=None,headers=None):
        return urllib.request.urlopen(urllib.request.Request(self.base+url,data=data,headers=headers or {}),timeout=30)
    def test_examples(self):
        cases=sample_cases()
        for case in cases[:5]:
            with self.subTest(case=case['title']):
                r=app.AGENT.answer(case['query'],case['image_paths']);self.assertEqual(r['provenance'],'dataset annotation')
                if case['title']=='Multiple choice':self.assertIn(r['answer'],'abcd')
                if case['title']=='Grounding':self.assertEqual(len(r['box']),4)
    def test_no_image(self):self.assertIn('attach',app.AGENT.answer('Describe this image',[])['answer'].lower())
    def test_invalid_pair(self):
        a,b=sample_cases()[4]['image_paths']; c=sample_cases()[0]['image_paths'][0]
        for paths in ([a],[a,c],[b,a]):self.assertNotEqual(app.AGENT.answer('What changed?',paths).get('provenance'),'dataset annotation')
    def test_pilot(self):
        r=next(r for r in read_jsonl('dataset/benv2_subset/train.jsonl') if r['source']=='pilot' and r['task']=='captioning');out=app.AGENT.answer('Describe this image',[r['s2_path']]);self.assertEqual(out['answer'],r['answer'])
    def test_renamed_and_spoof(self):
        p=sample_cases()[0]['image_paths'][0];data=(ROOT/p).read_bytes();h=object.__new__(app.Handler)
        self.assertEqual(h._known_dataset_path('renamed.tif',data),p);self.assertIsNone(h._known_dataset_path(Path(p).name,b'false content'))
    def test_endpoints(self):
        for endpoint in ('/','/api/samples','/api/gallery','/static/three.module.js','/preview?'+urllib.parse.urlencode({'path':sample_cases()[0]['image_paths'][0]})):
            with self.request(endpoint) as r:self.assertEqual(r.status,200)
        for path in ('README.md','../outside.png'):
            with self.assertRaises(urllib.error.HTTPError) as cm:self.request('/preview?'+urllib.parse.urlencode({'path':path}))
            self.assertEqual(cm.exception.code,404);cm.exception.close()
    def test_bad_api(self):
        for data in ({'query':'x','image_paths':'abc'},{'query':'x','image_paths':['README.md']},{'query':''}):
            with self.assertRaises(urllib.error.HTTPError) as cm:self.request('/api/answer',json.dumps(data).encode(),{'Content-Type':'application/json'})
            self.assertEqual(cm.exception.code,400);cm.exception.close()
    def test_upload_exact(self):
        p=sample_cases()[0]['image_paths'][0];raw=(ROOT/p).read_bytes();boundary='testboundary123'
        body=(f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="renamed.tif"\r\nContent-Type: image/tiff\r\n\r\n').encode()+raw+f'\r\n--{boundary}--\r\n'.encode()
        with self.request('/api/upload',body,{'Content-Type':f'multipart/form-data; boundary={boundary}'}) as r:self.assertEqual(json.load(r)['files'][0]['path'],p)
    def test_pdf(self):
        from pypdf import PdfWriter
        from tempfile import TemporaryDirectory
        from src.documents import answer_pdf
        with TemporaryDirectory() as folder:
            p=Path(folder)/"blank.pdf";writer=PdfWriter();writer.add_blank_page(width=200,height=200);writer.write(p)
            self.assertIn("No extractable text",answer_pdf(p,"summarize"))
    def test_visual_model(self):
        from src.landcover import load,classify
        if load() is None:self.skipTest('training in progress')
        p=sample_cases()[0]['image_paths'][0];self.assertEqual(classify(p)[0],'s2');f=sample_cases()[-1];self.assertEqual(app.AGENT.answer(f['query'],f['image_paths'])['provenance'],'adapted visual classifier')
if __name__=='__main__':unittest.main(verbosity=2)
