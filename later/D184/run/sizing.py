for n in (12288,16384,20480):
 print(n,'D114-based expected before new gate',round(n*41/3072,2),'stock triple',round(n*45/3072,2), 'rough CPU s @2 arms', round(n*127.79/3072/2,2), 'power scale delta vs target per 10000 if discordance 0.002',round(2.8*(0.002/n)**.5*10000,2))
