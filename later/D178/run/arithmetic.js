// Arithmetic only. No file access.
'use strict';
let n=1n;
for (let i=1n;i<=15n;i++) n=n*(i+15n)/i;
console.log('combinations',n,'raised to fourth',n**4n);
