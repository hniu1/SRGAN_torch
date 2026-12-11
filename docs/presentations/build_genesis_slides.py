"""Build editable slides and matching PDF/PNG previews from repository sources.

Dependencies: python-pptx, reportlab, Pillow. All geometry uses slide points.
"""
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
W, H = 960, 540
NAVY, TEAL, BLUE = '102A43', '007F82', '2463A6'
INK, MUTED, LIGHT, WHITE = '203B50', '52697D', 'EDF3F7', 'FFFFFF'
prs = Presentation()
prs.slide_width, prs.slide_height = Pt(W), Pt(H)
pdf = canvas.Canvas(str(OUT / 'genesis_program_manager.pdf'), pagesize=(W, H))
pdf.setTitle('Genesis | REFINE climate downscaling')


class Slide:
    def __init__(self, number, label, title, subtitle):
        self.slide = prs.slides.add_slide(prs.slide_layouts[6])
        self.im = Image.new('RGB', (W * 2, H * 2), '#'+WHITE)
        self.draw = ImageDraw.Draw(self.im)
        self.number = number
        self.box(0, 0, W, 8, TEAL)
        self.text(34, 25, 890, 18, label.upper(), 10, TEAL, True)
        self.text(34, 56, 900, 42, title, 27, NAVY, True)
        self.text(34, 106, 890, 36, subtitle, 13, MUTED)

    def box(self, x, y, w, h, fill, stroke=None, radius=False):
        shp = self.slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
            Pt(x), Pt(y), Pt(w), Pt(h))
        shp.fill.solid()
        shp.fill.fore_color.rgb = RGBColor.from_string(fill)
        if stroke:
            shp.line.color.rgb = RGBColor.from_string(stroke)
        else:
            shp.line.fill.background()
        if radius:
            shp.adjustments[0] = .08
        pdf.setFillColor(HexColor('#' + fill))
        pdf.setStrokeColor(HexColor('#' + (stroke or fill)))
        pdf.roundRect(x, H-y-h, w, h, 7 if radius else 0, fill=1, stroke=bool(stroke))
        coords = (x*2, y*2, (x+w)*2, (y+h)*2)
        if radius:
            self.draw.rounded_rectangle(coords, radius=14, fill='#'+fill, outline='#'+(stroke or fill))
        else:
            self.draw.rectangle(coords, fill='#'+fill, outline='#'+(stroke or fill))

    def text(self, x, y, w, h, text, size=14, color=INK, bold=False):
        tb = self.slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
        tf = tb.text_frame
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        font = ImageFont.truetype('/usr/share/fonts/truetype/DejaVuSans' + ('-Bold' if bold else '') + '.ttf', round(size*2))
        for i, line in enumerate(text.split('\n')):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = line
            p.font.name = 'Arial'
            p.font.size = Pt(size)
            p.font.bold = bold
            p.font.color.rgb = RGBColor.from_string(color)
            p.space_after = Pt(0)
            p.line_spacing = Pt(size * 1.3)
            pdf.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
            pdf.setFillColor(HexColor('#'+color))
            pdf.drawString(x, H-y-size-i*size*1.3, line)
            self.draw.text((x*2, (y+i*size*1.3)*2), line, font=font, fill='#'+color)

    def arrow(self, x, y, w=25, color=TEAL):
        shp = self.slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Pt(x), Pt(y), Pt(w), Pt(14))
        shp.fill.solid()
        shp.fill.fore_color.rgb = RGBColor.from_string(color)
        shp.line.fill.background()
        points = [(x,y+4),(x+w-8,y+4),(x+w-8,y),(x+w,y+7),(x+w-8,y+14),(x+w-8,y+10),(x,y+10)]
        path = pdf.beginPath()
        for i,(a,b) in enumerate(points):
            (path.moveTo if i==0 else path.lineTo)(a,H-b)
        path.close()
        pdf.setFillColor(HexColor('#'+color))
        pdf.drawPath(path,fill=1,stroke=0)
        self.draw.polygon([(a*2,b*2) for a,b in points],fill='#'+color)

    def card(self,x,y,w,h,kicker,title,body,fill=LIGHT):
        self.box(x,y,w,h,fill,radius=True)
        self.text(x+15,y+13,w-30,18,kicker,10,TEAL,True)
        self.text(x+15,y+39,w-30,44,title,19,NAVY,True)
        self.text(x+15,y+92,w-30,h-95,body,12,INK)

    def finish(self, notes, source):
        self.text(34, 505, 870, 20, source, 8, MUTED)
        self.text(912,505,30,20,str(self.number),9,MUTED)
        self.slide.notes_slide.notes_text_frame.text = notes
        self.im.save(OUT / f'genesis_slide_{self.number}.png')
        pdf.showPage()


def overview():
    s = Slide(1, 'Genesis mission | Program manager briefing',
              'From 25 km climate maps to 1 km detail',
              'Two-stage AI downscaling to support water and energy applications.')
    for x, label, resolution, body, n, color in [
        (34, 'INPUT MAPS', '25 km', 'Coarse daily\nclimate fields', 4, BLUE),
        (354, 'INTERMEDIATE MAPS', '5 km', 'Stage 1 output\nfeeds Stage 2', 10, TEAL),
        (674, 'OUTPUT MAPS', '1 km', 'Fine daily\nclimate fields', 20, TEAL),
    ]:
        s.box(x, 166, 240, 194, LIGHT, radius=True)
        s.text(x+16, 182, 208, 18, label, 10, color, True)
        s.text(x+16, 207, 208, 51, resolution, 36, NAVY, True)
        # Schematic grids indicate resolution, not measured climate values.
        s.box(x+16, 277, 72, 60, 'D6E6EA')
        for k in range(n+1):
            s.box(x+16+k*72/n, 277, .5, 60, WHITE)
            s.box(x+16, 277+k*60/n, 72, .5, WHITE)
        s.text(x+102, 284, 128, 51, body, 13, INK)
    for x, label in [(282, 'STAGE 1'), (602, 'STAGE 2')]:
        s.text(x, 224, 70, 18, label, 10, TEAL, True)
        s.arrow(x+1, 253, 61)
        s.text(x, 281, 70, 18, 'REFINE', 10, TEAL, True)
        s.text(x+9, 303, 70, 18, '5x', 11, MUTED)
    s.box(34, 379, 880, 43, NAVY, radius=True)
    s.text(49, 392, 850, 24,
           'Terrain and seasonal context guide both stages to recover local spatial detail.',
           15, WHITE, True)
    for x, title, body in [
        (34, 'JOINT CLIMATE FIELDS', 'Daily minimum / maximum\ntemperature + precipitation'),
        (334, 'TWO TRAINED MODELS', 'Same REFINE architecture;\nseparate weights for each stage'),
        (634, 'FINER SPATIAL INFORMATION', '25x finer spacing from input\nto output, along each axis'),
    ]:
        s.text(x, 439, 285, 18, title, 10, TEAL, True)
        s.text(x, 461, 285, 35, body, 12, INK)
    s.finish(
        'Genesis mission high-level workflow. REFINE takes daily minimum temperature, maximum temperature, '
        'and precipitation maps at approximately 25 km and produces approximately 5 km maps in Stage 1. '
        'Those predictions feed an independently trained second REFINE model to produce approximately 1 km maps. '
        'Each stage increases the number of cells along both axes by five. Both stages use terrain and seasonal information. '
        'This slide describes the implemented workflow and intended application; it does not claim validated skill for the cascade. '
        'Training uses aligned Daymet references over the TVA region. Grid spacings are exactly 0.25, 0.05, and 0.01 degrees; '
        'kilometer labels are approximate and vary with latitude. Grid icons are schematic, not data. '
        'REFINE expands to Resolution-Enhancement Framework Integrating Artificial Intelligence for Natural and Energy Systems. '
        'Authors: Haoran Niu and Deeksha Rastogi. Sources: README.md and docs/GENESIS.md.',
        'Sources: README.md; docs/GENESIS.md | Grid icons are schematic; kilometer resolutions are approximate.')


def backup(number=2):
    s=Slide(number,'Backup | REFINE architecture','How REFINE reconstructs finer climate maps',
            'One model design, trained separately for each resolution step.')
    # Main inference path.
    nodes=[(34,145,'CLIMATE INPUT','Daily Tmin / Tmax\nPrecipitation'),
           (213,145,'VARIABLE FUSION','Separate encoders\nCross-variable attention'),
           (392,145,'SPATIAL LEARNING','SwinV2 transformer\nResidual feature blocks'),
           (571,145,'5x UPSAMPLING','PixelShuffle\nFine-terrain fusion'),
           (750,145,'RECONSTRUCTION','Variable-specific heads\nFine-scale corrections')]
    for x,y,title,body in nodes:
        s.box(x,y,164,105,LIGHT,radius=True)
        s.text(x+10,y+13,149,18,title,9,TEAL,True)
        s.text(x+10,y+43,149,50,body,10.5,INK)
        if x<750:s.arrow(x+166,y+46,11)
    s.box(213,267,343,56,'E8F3F3',radius=True)
    s.text(225,278,325,40,'Coarse terrain + seasonal cycle\nCondition the fused input features',11,TEAL)
    s.box(571,267,343,56,'E8F3F3',radius=True)
    s.text(583,278,320,40,'Fine terrain + elevation anomaly\nGuide reconstruction at the target grid',11,TEAL)
    s.box(34,338,880,42,NAVY,radius=True)
    s.text(49,350,850,23,'Fine maps = bilinear-upsampled climate input + learned fine-scale corrections',15,WHITE,True)
    s.box(34,395,430,88,LIGHT,radius=True)
    s.text(48,407,402,17,'TRAINING OBJECTIVES',10,TEAL,True)
    s.text(48,431,402,45,'Reference-map fit + spatial gradients\nTemperature-order and precipitation-consistency penalties',10.5,INK)
    s.box(478,395,436,88,LIGHT,radius=True)
    s.text(492,407,408,17,'CASCADE VALIDATION',10,TEAL,True)
    s.text(492,431,408,45,'Train each stage against aligned reference maps.\nTest the full cascade to capture propagated errors.',10.5,INK)
    s.finish('REFINE: Resolution-Enhancement Framework Integrating Artificial Intelligence for Natural and Energy Systems. '
        'Architecture follows refine_downscaling/model.py. Each variable has a convolutional stem; cross-variable attention fuses them. '
        'Coarse static predictors and sine/cosine day-of-year condition the input. Residual SwinV2 groups extract spatial features. '
        'PixelShuffle expands each spatial dimension by five, fusing target-resolution static predictors plus an elevation anomaly. '
        'Separate decoders predict residuals added to bilinear interpolation in normalized space. '
        'Losses are soft penalties, not guarantees of exact conservation or physical consistency. '
        'Stage 2 is trained with reference 5 km inputs, so separate end-to-end validation is needed.',
        'Sources: refine_downscaling/model.py; losses.py; docs/GENESIS.md | Diagram describes implemented architecture')


if __name__=='__main__':
    overview()
    backup(2)
    prs.save(OUT/'genesis_program_manager.pptx')
    pdf.save()
