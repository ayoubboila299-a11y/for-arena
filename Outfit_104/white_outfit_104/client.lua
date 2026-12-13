local modelID = 104
local txd
local imported = false
local function cleanup()
    if imported then engineRestoreModel(modelID); imported = false end
    if isElement(txd) then destroyElement(txd) end
    txd = nil
end
addEventHandler("onClientResourceStart", resourceRoot, function()
    txd = engineLoadTXD("ballas3.txd")
    if not txd then outputDebugString("white_outfit_104: TXD load failed", 1); return end
    if not engineImportTXD(txd, modelID) then
        outputDebugString("white_outfit_104: TXD import failed", 1)
        cleanup()
        return
    end
    imported = true
end)
addEventHandler("onClientResourceStop", resourceRoot, cleanup)
