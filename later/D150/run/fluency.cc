// D150: static, non-personalized system language model. Input lines are
// simplified Chinese (no spaces), a single complete question or foil per line.
// All characters here are 3-byte BMP Han. No model fitting or user history.
#include <libime/core/languagemodel.h>
#include <vector>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace libime;
struct Best {
    double value = -std::numeric_limits<double>::infinity();
    std::string path;
};
void search(const LanguageModel& lm, std::string_view text, size_t pos,
            std::vector<std::string_view>& words, Best& best) {
    if (pos == text.size()) {
        const double value=lm.wordsScore(lm.beginState(), words);
        if (value > best.value) {
            best.value=value;
            best.path.clear();
            for (auto w: words) {
                if (!best.path.empty()) best.path+='/';
                best.path+=w;
            }
        }
        return;
    }
    for (size_t n: {3,6}) {
        if (pos + n > text.size()) break;
        const auto w = text.substr(pos, n);
        const auto id = lm.index(w);
        if (id == lm.unknown() || lm.isUnknown(id, w)) continue;
        words.push_back(w);
        search(lm, text, pos+n, words, best);
        words.pop_back();
    }
}
int main() {
    LanguageModel lm("/usr/lib/libime/zh_CN.lm");
    std::cout << std::setprecision(14);
    std::string s;
    while (std::getline(std::cin, s)) {
        if (s.size()%3 || s.empty() || s.size()>48) throw std::runtime_error("invalid length");
        for (size_t pos=0; pos<s.size(); pos+=3)
            if (((unsigned char)s[pos] >> 4)!=14) throw std::runtime_error("not all 3-byte chars");
        Best best;
        std::vector<std::string_view> words;
        search(lm, s, 0, words, best);
        if (!std::isfinite(best.value)) throw std::runtime_error("no known segmentation: " + s);
        std::cout << s << '\t' << best.value << '\t' << best.path << '\n';
    }
}
