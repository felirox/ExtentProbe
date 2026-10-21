# Caption leak score

log lesion-area fraction vs caption; lesion-bearing images only; MI Miller-Madow, 200-perm null; ridge 5-fold BoW 1-2gram, seed 0.

| set | n lesion | distinct captions | size-token frac | MI token | MI/H tercile, null-corrected (p) | MI/H decile, null-corrected | ridge R² (shuffled) |
|---|---|---|---|---|---|---|---|
| Kvasir/Train | 800 | 289 | 1.0 | size word | 0.5629 (0.005) | 0.3478 | 0.7746 (-0.0056) |
| Kvasir/Test | 100 | 66 | 1.0 | size word | 0.5716 (0.005) | 0.3152 | 0.6956 (-0.0316) |
| ClinicDB/Train | 490 | 202 | 1.0 | size word | 0.4441 (0.005) | 0.2764 | 0.675 (-0.0068) |
| ClinicDB/Test | 61 | 48 | 1.0 | size word | 0.4829 (0.005) | 0.2404 | 0.543 (-0.0457) |
| CVC300/Test | 60 | 23 | 1.0 | size word | 0.0205 (0.3085) | 0.0137 | 0.2357 (-0.0418) |
| ColonDB/Test | 360 | 101 | 1.0 | size word | 0.3464 (0.005) | 0.2424 | 0.7149 (-0.0105) |
| BKAI/Train | 800 | 349 | 0.9975 | size word | 0.1789 (0.005) | 0.1493 | 0.4835 (-0.0063) |
| BKAI/Test | 100 | 78 | 0.97 | size word | 0.2786 (0.005) | 0.188 | 0.5894 (-0.0129) |
| BUSI/Train | 517 | 197 | 1.0 | size word | 0.4775 (0.005) | 0.3142 | 0.7199 (-0.0061) |
| BUSI/Test | 65 | 55 | 1.0 | size word | 0.4667 (0.005) | 0.3221 | 0.5994 (-0.0955) |
| Covid19/Train | 5716 | 269 | 0.0 | whole caption | 0.4986 (0.005) | 0.3001 | 0.7446 (-0.001) |
| Covid19/Test | 2113 | 191 | 0.0 | whole caption | 0.5226 (0.005) | 0.3138 | 0.7741 (-0.0048) |
| cf orig/Train | 800 | 289 | 1.0 | size word | 0.5627 (0.005) | 0.3475 | 0.7746 (-0.003) |
| cf nosize/Train | 800 | 221 | 0.0 | whole caption | 0.1603 (0.005) | 0.0673 | 0.3698 (-0.0027) |
| cf null/Train | 800 | 1 | 1.0 | size word | 0.0 (0.4826) | 0.0002 | 0.0 (0.0) |
| cf shuffled/Train | 800 | 289 | 1.0 | size word | 0.0303 (0.0348) | 0.0125 | -0.0056 (-0.0027) |
| cf sizeonly/Train | 800 | 19 | 1.0 | size word | 0.5629 (0.005) | 0.3474 | 0.7596 (-0.0018) |
| cf fine3/Train | 800 | 301 | 1.0 | size word | 0.9985 (0.005) | 0.4178 | 0.8286 (-0.0028) |
| cf fine5/Train | 800 | 360 | 1.0 | size word | 0.7645 (0.005) | 0.691 | 0.911 (-0.0023) |
| cf fine10/Train | 800 | 459 | 1.0 | size word | 0.8771 (0.005) | 0.9904 | 0.9602 (-0.0022) |
| cf fine20/Train | 800 | 551 | 1.0 | size word | 0.9282 (0.005) | 0.9818 | 0.9774 (-0.0062) |
