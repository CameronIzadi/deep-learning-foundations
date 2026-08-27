#Two-Sum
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