# Mechanical artifact and numeric receipt gate, not a scientific review.
require 'json'
require 'digest'
out=File.read('output.txt')
raise unless out.include?('END GATES PASS') && out.include?('End supplemental independent first-window and release-page checks PASS')
raise unless File.read('brief.md').start_with?("---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D133")
raise unless File.read('brief.md').scan(/^## .+$/)==['## Verified','## What it means','## Open questions']
raise unless File.readlines('index_line.txt').size==1
raise unless JSON.parse(File.read('followups.json')).size<=2
['brief.md','index_line.txt','followups.json'].each do |f|
  body=File.read(f)
  nums=body.scan(/(?:[+-]?\d+(?:\.\d+)?%?)/).uniq
  missing=nums.reject {|v| out.include?(v) }
  ratios=body.scan(/\b\d+\/\d+\b/).uniq
  absent=ratios.reject {|v| out.include?(v) }
  puts "#{f} numeric literals #{nums.size}, missing #{missing.inspect}; fractions #{ratios.size}, missing #{absent.inspect}"
  raise if !missing.empty? || !absent.empty?
end
File.read('brief.md').scan(/`([^`]+)`/).flatten.each do |s|
  next if s.ascii_only?
  raise 'quote missing: '+s unless out.include?(s)
end
puts 'Receipts, schema, quotes PASS'
puts 'output.txt '+Digest::SHA256.file('output.txt').to_s
