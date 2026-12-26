#!/usr/bin/env perl
# Read-only text crosscheck, run in the verifier directory with `perl receipts.pl`.
use strict;
use warnings;
use utf8;
use open ':std', ':encoding(UTF-8)';
use JSON::PP;
use Digest::SHA qw(sha256_hex);
use Encode qw(encode_utf8);
use Cwd qw(getcwd);
die 'wrong cwd' unless getcwd =~ m{/20261225-burn-D59-brief-v$};
sub get_text { my ($p)=@_; open my $fh,'<',$p or die "$p: $!"; local $/; return scalar <$fh>; }
sub sha { return sha256_hex(encode_utf8(get_text($_[0]))); }
my $study='../20261225-xmas-D59';
my $w='../20261225-burn-D59-brief';
my $rep=get_text('replication.txt');
die 'incomplete' unless $rep =~ /REPLICATION COMPLETE\n\z/;
my $x=get_text("$study/output.txt");
my $p=get_text("$study/PREREG.md");
my @e=('',split(/\n/,$x));
my @p=('',split(/\n/,$p));
my $result=JSON::PP->new->decode(get_text('VERDICT.json'));
die 'invalid verdict' unless join(',',sort keys %$result) eq 'notes,verdict' && $result->{verdict} eq 'FIX' && length($result->{notes}) > 0;
my $notes="D59-brief-v / numeric and provenance audit\n";
sub record { $notes.=join('',@_)."\n"; }
for my $fn ("$w/brief.md","$w/index_line.txt","$w/PREREG.md",map { "$study/$_" } qw(PREREG.md analyze.py verify.py verify.txt output-first-run.txt output.txt)) {
    die "changed: $fn" if index($rep,sha($fn)) < 0;
}
if (-f "$w/output.txt") {
    my $more=get_text("$w/output.txt");
    record('Writer receipt now available, sha256 ',sha("$w/output.txt"));
    die 'writer receipt newly available: reconcile before filing' if index($rep,'ABSENT;')>=0;
} else {
    record('Writer-local output.txt missing on repeated checks. Primary numeric source = ', $study,'/output.txt (E); protocol = its PREREG.md (P); these are also the inputs indicated by the D59-brief writing task.');
}
record('Verified verdict schema: ',$result->{verdict},'. Source snapshots match independent rerun.');
record('Dates, D-identifiers, frontmatter and run paths are checked as metadata, not observations. Measurement occurrences include repeated denominators and signs.');
my $target=(split(/: /,get_text("$study/index_line.txt"),2))[0];
my $quote='The agents later included this poem in the model’s training data.';
my $greedy=(split /: /,$e[169],2)[1];
my %where;
# Use the relevant rows, not an arbitrary anywhere-in-the-file hit.
my @match=(
    [qr/^\*\*Short answer/,65],
    [qr/^\*\*F —/,8,13,18,51,58],
    [qr/^- \*\*F holds/,21,23,54,122],
    [qr/^- \*\*No power/,18,63,65,66],
    [qr/^\*\*D —/,72,76,'P85'],
    [qr/^- (?:Together|\*\*DROPPED)/,84],
    [qr/^- \*\*Registered calibration/,85,86,87,88,89],
    [qr/^- \*\*Exploratory checks/,129,130,132,137,144],
    [qr/^- \*\*KNOWN/,64,96,98],
    [qr/^- \*\*What the rank/,64,98],
    [qr/^- \*\*Exploratory:/,152,153,156],
    [qr/^- \*\*Recitation/,167],
    [qr/^The (?:vocabulary order|factor of)/,84,98],
    [qr/^(?:This passage|The passage)/,10,13],
    [qr/^MISMATCH by/,65,84,96,98,167],
    [qr/^The numbers and registered/,64,84,96,98,130],
);
sub lookup { my ($r)=@_; return $r =~ /^P(\d+)$/ ? $p[$1] : $e[$r]; }
sub check_numerals {
    my ($file,$body)=@_;
    my $n=0;
    for my $s (split /\n/,$body) {
        $s =~ s{(?:runs/)?20261225-(?:burn-D59-brief-v|xmas-D59)|\bD\d+\b}{}g;
        my @numbers=($s=~/([+-]?\d+(?:,\d{3})*(?:\.\d+)?%?)/g);
        next unless @numbers;
        my ($which)=grep { $s =~ $_->[0] } @match;
        die "unmapped number in $file: $s" unless $which;
        my @refs = @$which[1..$#$which];
        my @links;
        for my $value (@numbers) {
            my @r=grep {lookup($_)=~/(?<![+\-\d.,])\Q$value\E(?!\d|[.,]\d|%)/} @refs;
            die "no numeric source for $value in $file at @refs: $s" unless @r;
            push @links,$value.'@'.join('/',@r);
            $where{$_}=1 for @r;
        }
        $n+=scalar @numbers;
        record($file,': ',join(' ',@links));
    }
    die "empty $file" unless $n;
    record('Traced ', $n, ' numeric occurrences: ', $file);
    return $n;
}
for my $d ($w,'.') {
    my $doc="$d/brief.md";
    my $idx=$d eq $w? "$d/index_line.txt" : "$d/corrected_index_line.txt";
    my $body=get_text($doc);
    my $line=get_text($idx);
    die "bad index $idx" unless $line =~ s/\A\Q$target\E: (?=[^\n]+\n\z)//;
    die 'metadata' unless $body =~ s{\A---\nnote_type: project-brief\nproject_id: daughter-eim1\nbrief_id: D59\ndate: 2026-12-25\nrun: [^\n]+/20261225-xmas-D59\nexperiment_runner: runner-opus\nbrief_writer: runner-astra\n(?:verification_run: runs/20261225-burn-D59-brief-v\n)?tags: \[[^\n]*runner-astra\]\n---\n# D59 — An inch of gold\n}{};
    my $want='Verified|What it means|Open questions'.($d eq '.'?'|Verification':'');
    die 'section issue' unless join('|',$body=~/^## (.*)$/mg) eq $want;
    die 'quotation drift' unless index($body,$quote)>=0 and index($e[9],$quote)>=0 and index($body,'`'.$greedy.'`')>=0;
    die 'lost verdict' unless $body =~ /MISMATCH/ && $line =~ /MISMATCH/ && $body =~ /DROPPED/ && $body =~ /KNOWN/;
    record('Metadata, section order, quotes, verdict labels, one-line index target OK: ',$d);
    my $n=check_numerals($doc,$body);
    my $i=check_numerals($idx,$line);
    die 'writer measurement tally' if $d eq $w && ($n!=55 || $i!=9);
}
check_numerals('VERDICT.json',$result->{notes});
record('Independent rerun script sha256 ',sha('audit.py'));
record('Protocol checks: original P78–104 and P116–130 vs analyze.py:146–299; predictions P107–114 vs E108–115. F, D and L followed the stated decision order. Post hoc tests are after E117.');
record('Report source check: E8 counts 2 escaped copies paired with Translation. After collapsing escaped newlines I find 4 serialized matches including the translation widget and originalText field. All agree with the 84-character displayed passage up to blank lines. These are page representations, not separate posts or training examples.');
record('Operational notes: the auxiliary D17 bit-roundtrip initially stopped; see PREREG.md for the precision fix. The first supplemental scope.py launch timed out waiting for a shared slot; the background dpy retry completed. No change to evidence thresholds.');
record('P468 onward logs reinterpretation and exploration, including the grid change at P672–673. Frozen pre-deviation hash agrees with the archived first run. File evidence supports consistency, not external proof of chronology.');
record('DROPPED alone triggers MISMATCH with F holding. X1 uses uncalibrated raw ratios for the grid, not a separate power test at every setting. D does not establish inclusion or exclusion. The queue shorthand for inclusion conflates D with L.');
record('Control coverage and the purpose-written, trigram-filtered design do not warrant treating the registered rank as a calibrated p-value. Controls alone selected layout; Hume nevertheless ranks first under every layout.');
record('No writer run or model files modified. Independent rerun log follows.');
record($rep);
my $scope=get_text('scope.txt');
die 'incomplete scope log' unless index($scope,'Conditional comparison only:')>=0;
record($scope);
record('Source rows for context (verbatim excerpts; E = experiment output.txt, P = experiment PREREG.md):');
$where{$_}=1 for (5..13,18,21,23,51..58,63..66,72,76,83..90,95..98,105..117,122,129..132,137,144,152,153,156,167,169,176);
for my $i (sort {$a<=>$b} grep {/^\d+$/} keys %where) { record("E$i ",$e[$i]); }
for my $i (78..104,116..122,475..478,663..674) { record("P$i ",$p[$i]); }
record('VERIFICATION COMPLETE: FIX for scope and inference; quantitative reproduction passed.');
open my $fh,'>','output.txt' or die $!;
print $fh $notes;
close $fh or die $!;
print join("\n",grep { /^(?:Traced|Metadata|Verified verdict|Writer-local|VERIFICATION COMPLETE)/ } split(/\n/,$notes)),"\n";
