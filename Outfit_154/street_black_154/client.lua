local modelID = 154
local txd
local imported = false
local function cleanup()
    if imported then engineRestoreModel(modelID); imported = false end
    if isElement(txd) then destroyElement(txd) end
    txd = nil
end
addEventHandler("onClientResourceStart", resourceRoot, function()
    txd = engineLoadTXD("wmybe.txd")
    if not txd then outputDebugString("street_black_154: TXD load failed", 1); return end
    if not engineImportTXD(txd, modelID) then
        outputDebugString("street_black_154: TXD import failed", 1)
        cleanup()
        return
    end
    imported = true
end)
addEventHandler("onClientResourceStop", resourceRoot, cleanup)
