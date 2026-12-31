    bench_item = next((x for x in items if x["code"] == "02800"), None)
    bench_ret_50d = bench_item.get("ret_50d") if bench_item else None

    excess_list = []
    for x in items:
        r50 = x.get("ret_50d")
        if r50 is not None and bench_ret_50d is not None:
            ex = round(float(r50) - float(bench_ret_50d), 2)
        else:
            ex = None
        x["rs_50d_pct"] = ex
        if ex is not None:
            excess_list.append((x["code"], ex))

    n_valid = len(excess_list)
    if n_valid > 0:
        sorted_ex = sorted(excess_list, key=lambda t: t[1])
        rank_map = {}
        i = 0
        while i < n_valid:
            j = i
            while j + 1 < n_valid and sorted_ex[j + 1][1] == sorted_ex[i][1]:
                j += 1
            avg_rank = (i + j) / 2.0
            rating = int(round((avg_rank / max(n_valid - 1, 1)) * 98 + 1))
            rating = max(1, min(99, rating))
            for k in range(i, j + 1):
                rank_map[sorted_ex[k][0]] = rating
            i = j + 1
        for x in items:
            x["rs_rating"] = rank_map.get(x["code"])
    else:
        for x in items:
            x["rs_rating"] = None
