def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        raise ValueError("[iou]: degenerate box, x2 must be > x1 and y2 must be > y1.")

    # Intersection coordinates
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    # Touching or disjoint boxes yield 0.0 intersection
    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h

    if inter_area == 0.0:
        return 0.0

    # Union area
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union_area = area_a + area_b - inter_area

    return float(inter_area / union_area)

def nms(boxes, scores, iou_threshold=0.5) -> list[int]:
    if len(boxes) != len(scores):
        raise ValueError("[nms]: len of boxes and scores is different!")
    
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept = []
    for i in order:
        bix1, biy1, bix2, biy2 = boxes[i]
        if bix2 <= bix1 or biy2 <= biy1:
            raise ValueError("[nms]: degenerate box found")
        suppressed = False
        for k in kept:
            if iou(boxes[i], boxes[k]) > iou_threshold:
                suppressed = True
                continue
        if not suppressed:
            kept.append(i)
    return kept
        
def average_precision(dets, gts, iou_threshold=0.5) -> float:
    if len(gts) == 0:
        raise ValueError("[average_precision]: gts is empty")
    if len(dets) == 0:
        return 0.0
    dets_sorted = sorted(dets, key=lambda x: x[2], reverse=True)
    matched = set()
    tp = 0
    area = 0.0
    precisions, recalls = [0.0], [0.0]
    
    for count, (image_id, box, _) in enumerate(dets_sorted, start=1):
        best_iou, best_j = 0.0, None
        for j, (img_id, bx) in enumerate(gts):
            if j in matched:
                continue
            if img_id == image_id:
                iou_cur = iou(box, bx)
                if iou_cur > best_iou:
                    best_iou = iou_cur
                    best_j = j
        if best_j is not None and best_iou >= iou_threshold:
            tp += 1
            matched.add(best_j)     
        precisions.append(tp / count)
        recalls.append(tp / len(gts))

    for i in range(len(precisions)-2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    
    for i in range(1, len(recalls)):
        if recalls[i] > recalls[i - 1]:
            area += (recalls[i] - recalls[i - 1]) * precisions[i]
            
    return area