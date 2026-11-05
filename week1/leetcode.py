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

#Top K Frequent
class Solution:
    def topKFrequent(self, nums: list[int], k: int) -> list[int]:
        count = {}
        for val in nums:
            count[val] = count.get(val, 0) + 1
        ranked = sorted(count, key=count.get, reverse=True)
        return ranked[:k]
#print(Solution().topKFrequent([5,5,5,5,6,6,6,7,7,8], 2))

# k is how many values to return, not "everything but the least". count is
# value -> how many times it shows up, same .get(val, 0) + 1 line as Valid
# Anagram. sorted(count) goes over the keys, key=count.get makes it rank each
# key by its count instead of by the key itself. count.get has no () because
# sorted calls it for us on every key (count.get(5) -> 4). reverse=True puts
# the biggest count first, then [:k] keeps the top k.
# cost: counting is one pass O(n), sorting the m distinct values is
# O(m log m), so O(n log n) worst case. O(n) space for the dict.

#Longest Consecutive Sequence
class Solution:
    def longestConsecutive(self, nums: list[int]) -> int:
        s = set(nums)
        best = 0
        for x in s:
            if (x - 1) not in s:
                cur = x
                length = 1
                while cur + 1 in s:
                    length += 1
                    cur += 1
                best = max(best, length)
        return best
#print(Solution().longestConsecutive([100, 4, 200, 1, 3, 2]))

# consecutive means the values go up by 1 (1,2,3,4), positions dont matter.
# x in a list scans the whole list (n checks), so put nums in a set first:
# x in s is about 1 step. set(nums) also drops repeats like the two 0s.
# only start counting at the bottom of a run: if x - 1 is in s, x is in the
# middle of a run that starts lower, so skip it. otherwise walk up with
# while cur + 1 in s. the while checks before the body, so cur stops on the
# last number that IS in s (7,8,9 -> cur ends at 9, not 10).
# cost: each number gets one x - 1 check and is walked once inside its run,
# about 2n steps, so O(n) time. O(n) space for the set.

#Container With Most Water
class Solution:
    def maxArea(self, height: list[int]) -> int:
        best = 0
        L, R = 0, len(height) - 1
        while L < R:
            water = min(height[L], height[R]) * (R - L)
            best = max(best, water)
            if (height[L] < height[R]):
                L += 1
            else:
                R -= 1
        return best
        # BRUTE FORCE BELOW
        # for i in range(len(height)):
        #     for j in range(i+1, len(height)):
        #         water = min(height[i], height[j]) * (j-i)
        #         best = max(best, water)
        # return best
#print(Solution().maxArea([5,1,1,1,1,9,9]))

# water = min(height[L], height[R]) * (R - L): the shorter line sets the level.
# brute force (commented above) checks every pair, n*(n-1)/2 of them, O(n^2):
# TLE at n = 100,000 (5 billion pairs).
# two pointers: start at the widest pair (0, n-1) and move the SHORTER line in.
# safe because every skipped pair using the shorter line has a level no higher
# than it and a smaller width, so none can beat the pair just measured.
# L and R are positions (compare, move, width); height[L] and height[R] are the
# heights (level, which is shorter). R starts at len(height) - 1, not -1.
# cost: each step moves one pointer by 1, at most n-1 steps, O(n) time, O(1) space.

# 3Sum
class Solution:
    def threeSum(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        res = []
        for i in range(len(nums)):
            if i > 0 and nums[i] == nums[i - 1]:
                continue
            L, R = i + 1, len(nums) - 1
            while L < R:
                total = nums[i] + nums[L] + nums[R]
                if total < 0:
                    L += 1
                elif total > 0:
                    R -= 1
                else:
                    res.append([nums[i], nums[L], nums[R]])
                    L += 1
                    R -= 1
                    while L < R and nums[L] == nums[L - 1]:
                        L += 1
        return res
print(Solution().threeSum([-1, 0, 1, 2, -1, -4]))

# triplet = values from three different positions; the output can't repeat a
# triplet, but one triplet can repeat a value ([-1, -1, 2] uses two -1s).
# three loops is O(n^3), ~4.5 billion triples at n = 3000: too slow.
# sort first, fix nums[i], two pointers on the rest: total < 0 -> L += 1,
# total > 0 -> R -= 1, total == 0 -> record, move both. sorting is what makes
# this safe: moving L right never lowers a value, moving R left never raises one.
# duplicates: skip i when nums[i] == nums[i - 1] (i > 0 so i = 0 doesn't read
# nums[-1]); after a find, slide L past values equal to the one just used.
# continue skips to the next loop round; break leaves the loop.
# cost: sort O(n log n), then n values of i times an O(n) sweep, O(n^2) time.