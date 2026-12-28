# Usage from the run directory: ruby lock.rb. Assembles the numbered rows in marks/*.txt,
# six at a time. No access to a key, assigned conditions or numeric analysis required.
require 'digest'
rows = File.readlines('sheet.txt')
puts 'Pre-score inputs (no key opened)'
['PREREG.md','generate.py','analyze.py','RUBRIC.txt','sheet.txt','sealed.sha256'].each { |p| puts Digest::SHA256.file(p).to_s + '  ' + p }
marks = []
files = Dir['marks/*.txt'].sort
files.each do |f|
  File.readlines(f).each do |line|
    next if line.strip.empty?
    num,*v=line.split
    raise "#{f}: expect #{marks.length+1} not #{num}" unless num.to_i == marks.length+1
    raise "#{num}: #{v.inspect}" unless v.size==6 && v.all? { |x| x.match?(/\A[012X][UT]\z/) }
    marks.concat(v)
  end
end
puts "codes checked #{marks.length}/#{rows.length}"
raise if marks.length > rows.length
exit if marks.length < rows.length
text=marks.each_slice(6).map { |x| x.join(' ') }.join("\n")+"\n"
def putonce(p,t)
  if File.exist?(p)
    raise "changed file #{p}" if File.read(p)!=t
  else
    File.write(p,t,mode: 'wx')
  end
end
putonce('ratings.txt',text)
paths=['sealed.sha256','RUBRIC.txt','sheet.txt','ratings.txt','analyze.py','lock.rb']+files
lock=paths.map { |p| Digest::SHA256.file(p).to_s+'  '+p+"\n" }.join
putonce('locked.sha256',lock)
puts lock
puts 'LOCKED '+Digest::SHA256.file('locked.sha256').to_s
