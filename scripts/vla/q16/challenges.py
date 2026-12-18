"""Generator and robot-side selector are separate. The selector never accepts a scene."""
def pair(i, kind, mirror, repeat, rnd, obj_variant, variants, hues, hsv):
    isplate = kind == 'plate'
    colours = rnd.sample(list(hues), 3)
    objects, plates = [], []
    for k in range(1 if isplate else 2):
        shape, dims = variants[obj_variant(k, i)]
        c = colours[0 if kind == 'shape' else k]
        h = hues[c]
        objects.append(dict(slot=k, kind=shape, dims=dims, colour=c, hue=h,
                            rgb=hsv(h, .85, .8), half_h=dims[-1]/2, coloured=True))
    for k in range(2 if isplate else 1):
        c = colours[2-k]
        plates.append(dict(slot=k, half=.06, colour=c, hue=hues[c], rgb=hsv(hues[c], .85, .8)))
    loc = [(rnd.uniform(.31, .44), rnd.uniform(-.375, -.35)),
           (rnd.uniform(.31, .44), rnd.uniform(.07, .095))]
    if mirror: loc.reverse()
    key, fixed = ('p','o') if isplate else ('o','p')
    pos = {key+'0':loc[0],key+'1':loc[1],fixed+'0':(rnd.uniform(.31,.44),rnd.uniform(-.15,-.13))}
    first = rnd.randrange(2)
    rows = []
    for j in range(2):
        pick = first if repeat or not j else 1-first
        oi, pi = (0,pick) if isplate else (pick,0)
        o = objects[oi]
        text = f"put the {o['colour']} {o['kind']} on the {plates[pi]['colour']} plate"
        rows.append(dict(env=i+j,objects=objects,plates=plates,target=oi,target_plate=pi,
                         instruction=text,pos=pos,layout_ok=True,n_dropped=0,
                         pair=dict(id=i//2,swap='plate' if isplate else 'object')))
    return rows

def colours_from_text(text, palette):
    a,b = [palette[word] for word in text.split() if word in palette]
    return a,b

def choose(plan, centres, valid, palette, destination):
    """Output one hue, using only predicted wrist poses and visible candidate centroids."""
    import torch
    pose=plan['right_wrist_eef_9d'][:,:30]
    x,y=pose[...,3:6],pose[...,6:9]
    rot=torch.stack((x,y,torch.linalg.cross(x,y,dim=-1)),-2)
    grip=pose[...,:3]+rot@pose.new_tensor([.109,.061,0.])
    dist=torch.cdist(grip.float(),centres.float()).amin(1)
    dist=dist.masked_fill(~valid | (destination[:,None]==palette[None,:]),float('inf'))
    score,idx=dist.min(1)
    # No visible candidate -> an empty hue mask, counted as an abstention.
    return torch.where(score.isfinite(),palette[idx],torch.full_like(score,-1.))
