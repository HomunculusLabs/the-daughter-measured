use strict;
use warnings;
use utf8;
use open qw(:std :encoding(UTF-8));
sub text { my $p=shift; open my $f,'<',$p or die "$p: $!"; local $/; return <$f>; }
my $out=text('output.txt');
my $bad=0;
for my $p ('brief.md','index_line.txt') {
    my $s=text($p);
    if ($p eq 'index_line.txt') { die 'Expected one index line' unless ($s =~ tr/\n//)==1; }
    else { die 'Missing frontmatter or section' unless $s =~ /^---\ntags: \[daughter-eim1, brief, runner-astra\]\n---\n# .*?\n## Verified\n.*?\n## What it means\n.*?\n## Open questions\n/s; }
    my @nums=($s =~ /(\d+(?:\.\d+)?(?:e[+-]?\d+)?)/ig);
    my @missing=grep {index($out,$_)<0} @nums;
    print "$p: ",scalar(@nums)," numeric literals, ",scalar(@missing)," missing: @missing\n";
    $bad+=scalar(@missing);
    while($s =~ /`(~[^`\n]*貓)`/g){my $x=$1; die "Missing path $x" if index($out,$x)<0; print "  verbatim path OK: $x\n";}
}
for my $p (qw(PREREG.md analyze.py output.txt poem.txt brief.md index_line.txt search.json witness.tsv)) {die "missing/empty $p" unless -s $p;}
for my $phase (qw(premise search sample stats)) {die "missing $phase complete" unless index($out,"$phase complete")>=0;}
exit($bad?1:0);
