#Two-Sum
from typing import List
class Solution:
    def twoSum(self, nums: List[int], target: int) -> List[int]:
        for i in range(len(nums)):
            for j in range(i+1, len(nums)):
                if (target - nums[i] - nums[j]) == 0:
                    return [i,j]

#Contains-Duplicates
class Solution:
    def containsDuplicate(self, nums: List[int]) -> bool:
        s = set()
        for x in nums:
            if (x in s):
                return True
            else:
                s.add(x)
        return False

#Valid Anagram
class Solution:
    def isAnagram(self, s: str, t: str) -> bool:
        w1 = {}
        w2 = {}
        for ch in s:
            w1[ch] = w1.get(ch, 0) + 1 
        for ch in t:                         
            w2[ch] = w2.get(ch, 0) + 1
        return w1 == w2
#print(Solution().isAnagram("listen", "silent"))
#print(Solution().isAnagram("aab", "abb"))

# ch is the letter itself not the index position. starts at first letter
# then checks if its there, if not it adds it. we +1 so it starts at 1 instead
# of 0. return w1 == w2, returns a bool True or False so no need to write it

#Group Anagrams
class Solution:
    def groupAnagrams(self, strs: list[str]) -> list[list[str]]:
        d = {}
        for s in strs:
            key = tuple(sorted(s))
            if key not in d:
                d[key] = []
            d[key].append(s)
        return list(d.values())

# sorted(s) puts its letters in alphabetical order, so eat, tea and ate all become a,e,t. thats the fingerprint.
# repeated letters are kept (aab -> a,a,b) so aab and abb dont match.
# sorted gives back a list and a list cant be a dict key (it can change), so
# tuple() turns it into a tuple which can be a key.
# d is fingerprint -> bucket. the bucket is a list of the words with that
# fingerprint. if the key isnt in d yet we make an empty bucket first, then
# append the word. append changes the list in place so no = on that line.
# we never compare words to each other, the key does the matching. one pass.
# return list(d.values()) because the buckets are the values. list(d) alone
# gives the keys (the fingerprints)
# cost: each word gets sorted once, so about n words x (k log k) for length k.

#Best Time to Buy and Sell Stock
class Solution:
    def maxProfit(self, prices: list[int]) -> int:
        lowest = prices[0]
        best = 0
        for p in prices:
            lowest = min(lowest, p)
            best = max(best, (p - lowest))
        return best

# p is the price itself not the position. lowest is the cheapest price seen so
# far, best is the biggest profit so far. each day: update lowest, then check
# p - lowest as if we sold today. min and max return a value so they need =.
