[144,192,240,288,320].each {|n| puts [n,(1.96+0.842)*Math.sqrt(0.40/n), (1.96+0.842)*Math.sqrt(0.5/(n/3)), (1.96+0.842)*Math.sqrt(0.28/n)].inspect }
