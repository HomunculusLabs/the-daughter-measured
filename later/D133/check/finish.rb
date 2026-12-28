require 'json'
require 'digest'
v = JSON.parse(File.read('VERDICT.json'))
raise unless v.keys.sort==%w[notes verdict] && v['verdict']=='PASS' && !v['notes'].empty?
out=File.read('output.txt')
raise unless out.include?('All main gates and cross-checks PASS')
['VERDICT.json','AUDIT.md'].each do |f|
  words=File.read(f).scan(/[+-]?\d+\/\d+|[+-]?\d+(?:\.\d+)?%?/).uniq
  failwords=words.reject{|w| out.include?(w)}
  puts "#{f} unreceipted numerals: #{failwords.inspect}"; raise unless failwords.empty?
end
raise unless out.include?(Digest::SHA256.file('../20261227-burn-D133/output.txt').hexdigest)
puts 'Verdict schema, references, evidence and original output pin PASS'
