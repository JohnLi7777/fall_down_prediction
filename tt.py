
def moveZeroes(nums):
    n = len(nums)
    left = right = 0
    while right < n:
        if nums[right] != 0:
            nums[left], nums[right] = nums[right], nums[left]
            left += 1
        right += 1

def removeDuplicates(nums):
    """
    :type nums: List[int]
    :rtype: int
    """
    fast = slow = 1

    while fast < len(nums):
        if nums[fast] != nums[fast - 1]:
            nums[slow] = nums[fast]
            slow += 1
        fast += 1

    return slow


if __name__ == '__main__':
    nums1 = [0,1,0,3,12]
    moveZeroes(nums1)
    print(nums1)
    nums2 = [0,0,1,1,1,2,2,3,3,4]
    removeDuplicates(nums2)
    print(nums2)

