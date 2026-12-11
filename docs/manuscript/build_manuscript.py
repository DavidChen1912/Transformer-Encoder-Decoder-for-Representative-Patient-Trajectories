from pathlib import Path
import os,re,sys
sys.path.append('/tmp/ot-paper-deps')
os.environ['MPLCONFIGDIR']='/tmp/ot-paper-mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.platypus import Flowable,SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak,KeepTogether,CondPageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from xml.sax.saxutils import escape
from PIL import Image as PILImage
import hashlib,numpy as np
from matplotlib.mathtext import MathTextParser
from matplotlib.font_manager import FontProperties
from pdfrw import PdfReader
from pdfrw.buildxobj import pagexobj
from pdfrw.toreportlab import makerl
plt.rcParams.update({'mathtext.fontset':'stix','font.family':'STIXGeneral','pdf.fonttype':42,'ps.fonttype':42})
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ASSETS=HERE/'figures';ASSETS.mkdir(exist_ok=True)
OUT=ROOT/'docs'/'ot_transformer_manuscript.pdf'
FONTROOT=Path(matplotlib.get_data_path())/'fonts'/'ttf'
for name,f in [('Body','STIXGeneral'),('Bold','STIXGeneralBol'),('Italic','STIXGeneralItalic')]:
 pdfmetrics.registerFont(TTFont(name,str(FONTROOT/(f+'.ttf'))))
pdfmetrics.registerFont(TTFont('Sans','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Bold',italic='Italic',boldItalic='Bold')
styles={
'p':ParagraphStyle('p',fontName='Body',fontSize=10.5,leading=13.6,alignment=4,spaceAfter=6,autoLeading='max',allowWidows=0,allowOrphans=0),
'h1':ParagraphStyle('h1',fontName='Bold',fontSize=13,leading=17,spaceBefore=11,spaceAfter=6,keepWithNext=True),
'h2':ParagraphStyle('h2',fontName='Bold',fontSize=10.5,leading=14,spaceBefore=8,spaceAfter=5,keepWithNext=True),
'table_caption':ParagraphStyle('table_caption',fontName='Bold',fontSize=9,leading=11,spaceBefore=5,spaceAfter=4,keepWithNext=True),
'caption':ParagraphStyle('caption',fontName='Body',fontSize=8.5,leading=10.5,spaceAfter=8),
'cell':ParagraphStyle('cell',fontName='Body',fontSize=8,leading=10.5),
 'title':ParagraphStyle('title',fontName='Bold',fontSize=19,leading=24,alignment=1,spaceAfter=12),
'sub':ParagraphStyle('sub',fontName='Body',fontSize=12,leading=16,alignment=1,spaceAfter=16)}
story=[];eqcount=0

class VectorEquation(Flowable):
 def __init__(self,file,maxwidth=420):
  Flowable.__init__(self)
  self.xobj=pagexobj(PdfReader(str(file)).pages[0])
  box=list(map(float,self.xobj.BBox));self.origw=box[2]-box[0];self.origh=box[3]-box[1]
  # Constant 11.5 pt display mathematics; over-wide equations require explicit line breaks.
  self.scale=1;self.width=self.origw;self.height=self.origh
  if self.width>maxwidth:raise ValueError(f'Equation needs line breaking: {file}, width={self.width}')
 def draw(self):
  self.canv.saveState();self.canv.scale(self.scale,self.scale)
  self.canv.doForm(makerl(self.canv,self.xobj));self.canv.restoreState()

def equation(s):
 global eqcount
 eqcount+=1
 fig=plt.figure(figsize=(8,.7));fig.patch.set_alpha(0)
 tx=fig.text(.5,.5,'$'+s+'$',ha='center',va='center',fontsize=11.5,color='black')
 fig.canvas.draw();bbox=tx.get_window_extent().transformed(fig.dpi_scale_trans.inverted()).expanded(1.025,1.2)
 file=ASSETS/f'equation-{eqcount:02d}.pdf'
 fig.savefig(file,bbox_inches=bbox,transparent=True,pad_inches=.035)
 fig.savefig(file.with_suffix('.png'),dpi=350,bbox_inches=bbox,transparent=True,pad_inches=.035);plt.close(fig)
 t=Table([[VectorEquation(file),Paragraph(f'({eqcount})',styles['cell'])]],colWidths=[432,36])
 t.setStyle(TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('ALIGN',(0,0),(-1,-1),'CENTER'),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
 story.append(t)

def existing_image(path):
 file=ROOT/path
 image=PILImage.open(file).convert('RGB')
 # Preserve all original annotations while removing only blank outer padding.
 from PIL import ImageChops
 box=ImageChops.difference(image,PILImage.new('RGB',image.size,'white')).point(lambda x:255 if x>18 else 0).getbbox()
 objective_figure=file.parent==ROOT/'docs/charts' and file.name in ('structure-objective.png', 'coverage-loss.png', 'complexity-loss.png')
 if box and not objective_figure:
  x0,y0,x1,y1=box;pad=18;image=image.crop((max(0,x0-pad),max(0,y0-pad),min(image.width,x1+pad),min(image.height,y1+pad)))
 cropped=ASSETS/('placed-'+file.name);image.save(cropped)
 widths={'car-t-dynamics.png':416,'project-workflow.png':440,'shared-cell-states.png':450,'ot-candidate-paths.png':404,'token-embedding.png':425,'encoder-block.png':468,'representative-trajectory.png':468,'structure-objective.png':305,'coverage-loss.png':305,'complexity-loss.png':305,'patient-gradient-accumulation.png':404,'tensor-flow.png':445}
 width=400 if objective_figure else widths.get(file.name,468);height=width*image.height/image.width
 story.append(Image(str(cropped),width,height))

INLINE=ASSETS/'inline';INLINE.mkdir(exist_ok=True)
inline_parser=MathTextParser('agg')
inline_cache={}
def inline_math(expr,size=10.5):
 key=(expr,size)
 if key not in inline_cache:
  parsed=inline_parser.parse('$'+expr+'$',dpi=600,prop=FontProperties(size=size))
  alpha=np.asarray(parsed.image)
  rgba=np.zeros((*alpha.shape,4),dtype=np.uint8);rgba[:,:,3]=alpha
  file=INLINE/(hashlib.sha256((expr+str(size)).encode()).hexdigest()[:20]+'.png');PILImage.fromarray(rgba).save(file)
  h,w=alpha.shape;scale=72/600
  inline_cache[key]=f'<img src="{file}" width="{w*scale:.4f}" height="{h*scale:.4f}" valign="{-parsed.depth*scale:.4f}"/>'
 return inline_cache[key]
def rich(text,math_size=10.5):
 chunks=re.split(r'(\$[^$]+\$|`[^`]+`)',text.replace('\n',' '))
 result=[]
 for chunk in chunks:
  if chunk.startswith('$') and chunk.endswith('$'):result.append(inline_math(chunk[1:-1],math_size))
  elif chunk.startswith('`') and chunk.endswith('`'):result.append('<font name="Courier" size="8.7">'+escape(chunk[1:-1])+'</font>')
  else:
   chunk=escape(chunk);chunk=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',chunk);result.append(chunk)
 return ''.join(result)

def maketable(lines):
 data=[[Paragraph(rich(x.strip().replace('_', '_\u200b') if x.strip().endswith('.py') or '.py (' in x else x.strip(),8),styles['cell']) for x in row.split('|')] for row in lines]
 n=len(data[0]);t=Table(data,colWidths=[468/n]*n,repeatRows=1,hAlign='CENTER')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eef4')),('LINEABOVE',(0,0),(-1,0),.7,colors.HexColor('#20384d')),('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#20384d')),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor('#20384d')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
 items=[t]
 if story and isinstance(story[-1],Paragraph) and story[-1].style.name in ('h1','h2','table_caption'):
  items.insert(0,story.pop())
 story.extend([KeepTogether(items),Spacer(1,9)])

text=(HERE/'manuscript.md').read_text(encoding='utf-8-sig')
blocks=text.strip().split('\n\n')
for b in blocks:
 b=b.strip()
 if b.startswith('$$'):equation(b[2:-2].strip())
 elif b.startswith('@image '):existing_image(b[7:].strip())
 elif b=='@page':story.append(PageBreak())
 elif b.startswith('@table\n'):maketable(b.splitlines()[1:])
 elif b.startswith('**Table '):story.append(Paragraph(rich(b),styles['table_caption']))
 elif b.startswith('# '):story.append(Paragraph(escape(b[2:]),styles['title']))
 elif b.startswith('### '):story.append(Paragraph(escape(b[4:]),styles['h2']))
 elif b.startswith('## '):story.append(Paragraph(escape(b[3:]),styles['h1']))
 elif b.startswith('@meta '):story.append(Paragraph(escape(b[6:]),styles['sub']))
 elif b.startswith('@caption '):
  caption=Paragraph(escape(b[9:]),styles['caption'])
  if story and isinstance(story[-1],Image):
   picture=story.pop();story.append(KeepTogether([picture,Spacer(1,5),caption]))
  else:story.append(caption)
 else:
  story.append(Paragraph(rich(b),styles['p']))
def footer(c,doc):
 c.saveState();c.setStrokeColor(colors.HexColor('#b5bec8'));c.setLineWidth(.4);c.line(72,43,540,43);c.setFont('Sans',7);c.setFillColor(colors.HexColor('#586675'));c.drawRightString(540,31,str(doc.page));c.restoreState()
doc=SimpleDocTemplate(str(OUT),pagesize=(612,792),leftMargin=72,rightMargin=72,topMargin=48,bottomMargin=57,title='Optimal Transport Pretraining for Patient Trajectories: A Transformer Encoder-Decoder Benchmark',author='JING-WEI CHEN',pageCompression=1)
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT);print('Equations:',eqcount)







