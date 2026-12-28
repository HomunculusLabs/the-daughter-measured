// D150-v: enumerate segmentation masks, not recursive search. Verify the stored path too.
#include <libime/core/languagemodel.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
using namespace std;
int main() {
    libime::LanguageModel model("/usr/lib/libime/zh_CN.lm");
    string annotated;
    cout << setprecision(17);
    while (getline(cin, annotated)) {
        string s; unsigned path = 0;
        for (char c: annotated) {
            if(c=='/') path |= 1u << (s.size()/3-1);
            else s+=c;
        }
        int n = int(s.size()) / 3;
        if(n<2 || n>10 || n*3!=int(s.size())) return 1;
        float best=-INFINITY, old=-INFINITY;
        for (unsigned mask=0;mask<(1u<<(n-1));mask++) {
            vector<string_view> seq;
            int start=0;
            for(int end=1;end<=n;++end) {
                if(end-start > 2) break;
                if(end!=n && !(mask&(1u<<(end-1)))) continue;
                string_view token(s.data()+start*3, (end-start)*3);
                auto id=model.index(token);
                if(id==model.unknown() || model.isUnknown(id,token)) break;
                seq.push_back(token);
                start=end;
            }
            if(start!=n) continue;
            float value=model.wordsScore(model.beginState(),seq);
            best=max(best,value);
            if(mask==path) old=value;
        }
        if(!isfinite(best) || old!=best) return 2;
        cout << s << '\t' << best << '\n';
    }
}
