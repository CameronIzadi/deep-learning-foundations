#Longest Substring Without Repeating Characters
class Solution:
    def lengthOfLongestSubstring(self, s: str) -> int:
        best = 0
        left = 0
        for i in range(len(s)):
            if s[i] in s[left:i]:
                left = s.index(s[i], left) + 1
            best = max(best, len(s[left:i+1]))
        return best

# for word, expected in [("abcabcbb", 3), ("bbbbb", 1), ("pwwkew", 3), ("", 0),
#                        ("dvdf", 3), ("abcad", 4), ("abaca", 3), ("abc", 3)]:
#     print(word, Solution().lengthOfLongestSubstring(word), expected)

# s[i] is the letter, i is the position. the window is s[left:i], the letters
# before s[i] (stops before i so the letter isnt checked against itself).
# on a repeat, left jumps to one past the earlier copy; .index(s[i], left)
# searches from left so it finds the copy inside the window. best updates every
# pass, below the if, so a window that runs to the end still counts.
# cost: O(n * w), w = window length (at most ~95 chars), so linear in practice.
