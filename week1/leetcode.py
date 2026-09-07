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
print(Solution().isAnagram("listen", "silent"))
print(Solution().isAnagram("aab", "abb"))

# ch is the letter itself not the index position. starts at first letter
# then checks if its there, if not it adds it. we +1 so it starts at 1 instead
# of 0. return w1 == w2, returns a bool True or False so no need to write it