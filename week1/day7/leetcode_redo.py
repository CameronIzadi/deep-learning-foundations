class Solution:
    def maxArea(self, height: list[int]) -> int:
        best = 0
        L, R = 0, len(height) - 1
        while L < R:
            water = min(height[L], height[R]) * (R - L)
            best = max(best, water)
            if height[L] < height[R]:
                L += 1
            else:
                R -= 1
        return best
print(Solution().maxArea([9,9,1,1,1,1,1,5]))
