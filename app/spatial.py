"""Geospatial feature model: coordinate projection and route compactness (not pretrained GeoFM)."""
import math
from PIL import Image, ImageDraw
from app.problem import route_coordinates

COLORS=['#2B70C9','#C56B1A','#008B79','#AB4B9C','#6963BD','#D34242']
def report(p,routes,path):
    nodes=p['nodes']; lat0=nodes[0]['lat']; lon0=nodes[0]['lon']
    project=lambda lon,lat: ((lon-lon0)*111*math.cos(math.radians(lat0)),(lat-lat0)*111)
    xy=[project(x['lon'],x['lat']) for x in nodes]
    ends=p.get('endpoints',{'start':nodes[0],'end':nodes[0]})
    bounds=xy+[project(x['lon'],x['lat']) for x in ends.values() if x is not None]
    xs,ys=zip(*bounds); scale=min(660/max(max(xs)-min(xs),.01),400/max(max(ys)-min(ys),.01))
    screen=lambda x,y:(70+(x-min(xs))*scale,480-(y-min(ys))*scale)
    pts=[screen(*v) for v in xy]
    img=Image.new('RGB',(800,540),'#F4F7FB'); d=ImageDraw.Draw(img); d.text((25,20),f"{p['region']} | {p['id']} | schematic, NOT road geometry",fill='#142B43')
    compact=[]
    for i,r in enumerate(routes):
        if not r: continue
        path_pts=[screen(*project(*c)) for c in route_coordinates(p,r)]
        if len(path_pts)>1: d.line(path_pts,fill=COLORS[i%len(COLORS)],width=3)
        mx=sum(xy[j][0] for j in r)/len(r); my=sum(xy[j][1] for j in r)/len(r); compact.append(sum(math.hypot(xy[j][0]-mx,xy[j][1]-my) for j in r)/len(r))
    for j,(x,y) in enumerate(pts):
        if j==0: continue
        d.ellipse((x-4,y-4,x+4,y+4),fill='#182F46' if j else '#E3A328'); d.text((x+5,y-9),str(j),fill='#182F46')
    for label,z in ends.items():
        if z is not None:
            x,y=screen(*project(z['lon'],z['lat'])); d.ellipse((x-6,y-6,x+6,y+6),fill='#E3A328'); d.text((x+7,y-10),label,fill='#182F46')
    img.save(path)
    return {'mean_route_radius_km':sum(compact)/len(compact) if compact else None,'route_count':len(routes),'representation':'local equirectangular projection; not a learned geospatial foundation model'}
